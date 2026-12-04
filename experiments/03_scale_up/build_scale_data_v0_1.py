#!/usr/bin/env python3
"""Freeze stratified, provenance-preserving train/dev views without opening final_test."""
from __future__ import annotations

import collections
import hashlib
import heapq
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_data_v0_1 as pilot

CONFIG = ROOT / "configs/training/scale_four_operations_v0_1.json"
DEST = ROOT / "outputs/experiments/scale_four_operations_v0_1/data"
OPS = ("produce", "judge", "choose", "change")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def stratum(row):
    fn = row["function_id"]
    source = row["source"]["dataset_id"]
    lang = row.get("language", "und")
    if fn == "answer_from_given_passage":
        return "produce/squad" if source == "squad" else f"produce/tydi/{lang}" if source == "tydiqa_primary" else None
    if fn == "math_word_problem" and source == "gsm8k": return "produce/math"
    if fn == "itemized_response_check_synthetic": return "judge/table"
    if fn == "itemized_response_check_anli": return "judge/anli"
    if fn == "itemized_response_check_scifact": return "judge/scifact"
    if fn == "multi_constraint_choice_or_abstain": return "choose/table"
    if fn == "multiple_choice" and source in ("ai2_arc", "mmlu_all", "ceval"):
        return "choose/" + {"ai2_arc": "arc", "mmlu_all": "mmlu", "ceval": "ceval"}[source]
    if fn == "choose_response_given_material": return "choose/halueval"
    if fn == "executable_python_repair_synthetic": return "change/python"
    if fn == "multilingual_exact_span_redaction": return f"change/redact/{lang}"
    return None


def convert(row, category):
    inp, ref = row["input"], row["reference"]
    kind = category.split("/")[1]
    meta = {"sample_id": row["sample_id"], "operation": row["operation"], "stratum": category,
            "group_keys": row["group_keys"], "language": row.get("language", "und"),
            "source": row["source"], "quality": row.get("quality", {}), "function_id": row["function_id"]}
    if category.startswith("produce/") and kind in ("squad", "tydi"):
        passage, question, answer = inp.get("passage", ""), inp.get("question", ""), ref.get("output_text", "")
        if not (100 <= len(passage) <= 1100 and question and 1 <= len(answer) <= 80 and answer in passage): return None
        candidates = [x.get("text", "") for x in ref.get("acceptable_source_spans", [])]
        answers = sorted({answer, *(x for x in candidates if x and x in passage)})
        meta.update(task_kind="span", instruction="Answer the question using only the passage. Return the shortest exact answer span, without explanation.\nPassage: " + passage + "\nQuestion: " + question,
                    target=answer, context={"passage": passage, "answers": answers}, rejected=None)
    elif category == "produce/math":
        number = str(ref.get("final_number", "")).replace(",", "")
        try:
            wrong = str(Decimal(number) + 1)
        except InvalidOperation:
            return None
        if not number or not inp.get("question"): return None
        meta.update(task_kind="number", instruction="Solve the problem and return only the final numeric answer.\nProblem: " + inp["question"],
                    target=number, context={"answer": number}, rejected=wrong)
    elif category in ("judge/table", "choose/table", "change/python"):
        item = pilot.convert(row)
        if item is None: return None
        meta.update(task_kind={"judge/table": "table_judge", "choose/table": "table_choice", "change/python": "python"}[category],
                    instruction=item["instruction"], target=item["target"], context=item["context"], rejected=item["rejected"])
        if category == "judge/table":
            meta["instruction"] = meta["instruction"].replace("ITEM|LABEL|CANDIDATE.FIELD|VALUE", "ITEM|LABEL|CANDIDATE.FIELD|VALUE|EXPLANATION")
            meta["instruction"] = meta["instruction"].replace("Return only the four lines.", "Add one short explanation based on the cited value to each line. Return only the four lines.")
            explanations = [x["explanation"].replace("|", "/").replace("\n", " ") for x in ref["items"]]
            meta["target"] = "\n".join(a + "|" + b for a, b in zip(item["target"].splitlines(), explanations, strict=True))
            lines = meta["target"].splitlines(); parts = lines[0].split("|")
            parts[1] = "contradicted" if parts[1] == "supported" else "supported"
            meta["rejected"] = "\n".join(["|".join(parts)] + lines[1:])
    elif category == "judge/anli":
        items = ref.get("items", [])
        statements = inp.get("candidate_response", [])
        if len(items) != len(statements) or not items or not inp.get("material"): return None
        if any(x.get("label") not in ("entailment", "contradiction", "neutral") or not x.get("source_annotator_reason") for x in items): return None
        lines = [x["item_id"] + "|" + x["label"] + "|" + " ".join(x["source_annotator_reason"].replace("|", "/").split()) for x in items]
        meta.update(task_kind="anli_judge", instruction="For each claim, compare it to the material. Return ITEM|LABEL|RATIONALE, one line per item. LABEL is entailment, contradiction, or neutral. Explain using the material.\nMaterial: " + inp["material"] + "\nClaims:\n" + "\n".join(x["item_id"] + ": " + x["text"] for x in statements),
                    target="\n".join(lines), context={"items": items}, rejected=None)
    elif category == "judge/scifact":
        items, statements = ref.get("items", []), inp.get("candidate_response", [])
        if len(items) != len(statements) or not items: return None
        material_lines = []
        for material in inp.get("materials", []):
            material_lines.append(material["material_id"] + ": " + material.get("title", ""))
            material_lines.extend(material["material_id"] + "." + s["id"] + ": " + s["text"] for s in material["sentences"])
        if any(x.get("label") not in ("supported", "refuted") or not x.get("evidence_sets") for x in items): return None
        lines = [x["item_id"] + "|" + x["label"] + "|" + ",".join(x["material_id"] + "." + e for e in x["evidence_sets"][0]) for x in items]
        meta.update(task_kind="scifact_judge", instruction="For each claim, inspect its linked abstract and return ITEM|LABEL|EVIDENCE_IDS. LABEL is supported or refuted. Cite the relevant sentence IDs.\nAbstracts:\n" + "\n".join(material_lines) + "\nClaims:\n" + "\n".join(x["item_id"] + " (" + x["material_id"] + "): " + x["text"] for x in statements),
                    target="\n".join(lines), context={"items": items, "materials": inp.get("materials", [])}, rejected=None)
    elif category.startswith("choose/") and kind in ("arc", "mmlu", "ceval", "halueval"):
        candidates = inp.get("candidates", [])
        ids = [str(x.get("id", "")) for x in candidates]
        answer = str(ref.get("answer_id", ""))
        if len(ids) < 2 or len(set(ids)) != len(ids) or answer not in ids or any(not x.get("text") for x in candidates): return None
        if any(not x.isalnum() or len(x) > 3 for x in ids): return None
        prefix = ("Material: " + inp.get("material", "") + "\n") if kind == "halueval" else ""
        question = inp.get("question", "")
        if not question: return None
        instruction = "Choose the best answer. Return only the candidate ID.\n" + prefix + "Question: " + question + "\nCandidates:\n" + "\n".join(str(c["id"]) + ": " + c["text"] for c in candidates)
        wrong = next(x for x in ids if x != answer)
        meta.update(task_kind="mcq", instruction=instruction, target=answer, context={"answer": answer, "ids": ids}, rejected=wrong)
    elif category.startswith("change/redact/"):
        original, old, replacement = inp.get("original_text", ""), inp.get("old_text", ""), inp.get("replacement", "")
        target = ref.get("output_text", "")
        if not old or original.count(old) != 1 or original != original.strip() or target != target.strip(): return None
        if original.replace(old, replacement, 1) != target: return None
        if len(original) > 1000 or not replacement: return None
        meta.update(task_kind="redact", instruction="Replace the exact indicated text with the marker once. Return the complete passage, changing nothing else.\nText to replace: " + old + "\nMarker: " + replacement + "\nPassage:\n" + original,
                    target=target, context={"original": original, "old": old, "replacement": replacement}, rejected=original)
    else:
        return None
    return meta


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    manifest_path = ROOT / cfg["dataset_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    buckets = collections.defaultdict(list)
    seen_ids = set()
    raw_counts = collections.Counter()
    sources = []
    for component in manifest["train_and_validation_components"]:
        split = component["split"]
        if split not in ("candidate_train", "candidate_validation"): raise ValueError("Unexpected split")
        path = ROOT / component["path"]
        if sha(path) != component["sha256"]: raise ValueError(f"Source hash mismatch: {path}")
        sources.append({"path": component["path"], "sha256": component["sha256"], "split": split})
        print("SCAN", split, path.parent.parent.name, flush=True)
        with path.open(encoding="utf8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("candidate_split") != split: raise ValueError("Input split mismatch")
                category = stratum(row)
                quota = cfg["quotas"][split].get(category, 0)
                if not quota: continue
                raw_counts[(split, category)] += 1
                rank = int(hashlib.sha256(f"{cfg['seed']}|{split}|{category}|{row['sample_id']}".encode()).hexdigest(), 16)
                heap = buckets[(split, category)]
                entry = (-rank, row["sample_id"], row)
                if len(heap) < quota * 6: heapq.heappush(heap, entry)
                elif entry[0] > heap[0][0]: heapq.heapreplace(heap, entry)
    result = collections.defaultdict(list)
    diagnostics = {}
    selected_groups = collections.defaultdict(set)
    for split, categories in cfg["quotas"].items():
        for category, quota in categories.items():
            groups = set(); invalid = too_long = 0
            for _, _, row in sorted(buckets[(split, category)], reverse=True):
                if not row.get("group_keys") or row["group_keys"][0] in groups: continue
                item = convert(row, category)
                if item is None: invalid += 1; continue
                chat = tokenizer.apply_chat_template([{"role": "user", "content": item["instruction"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                plen = len(tokenizer.encode(chat, add_special_tokens=False))
                tlen = len(tokenizer.encode(item["target"], add_special_tokens=False)) + 1
                if plen > cfg["max_prompt_tokens"] or tlen > cfg["max_target_tokens"] or plen + tlen > cfg["max_total_tokens"]:
                    too_long += 1; continue
                key = (split, item["sample_id"])
                if key in seen_ids: raise ValueError(f"Duplicate sample ID: {key}")
                seen_ids.add(key)
                item["prompt_tokens"] = plen; item["target_tokens"] = tlen
                groups.add(item["group_keys"][0]); selected_groups[split].update(item["group_keys"])
                result[(split, item["operation"])].append(item)
                if len(groups) >= quota: break
            diagnostics[split + "/" + category] = {"requested": quota, "raw_candidates": raw_counts[(split, category)],
                "selected": len(groups), "invalid_seen": invalid, "token_limit_seen": too_long}
            print("STRATUM", split, category, len(groups), "/", quota, flush=True)
    overlap = selected_groups["candidate_train"] & selected_groups["candidate_validation"]
    if overlap: raise ValueError(f"Known train/validation group overlap: {len(overlap)}")
    if any(not result[(split, op)] for split in cfg["quotas"] for op in OPS): raise ValueError("An operation/split is empty")
    DEST.mkdir(parents=True)
    files = {}
    for (split, op), rows in sorted(result.items()):
        rows.sort(key=lambda x: hashlib.sha256((str(cfg["seed"]) + "|" + x["sample_id"]).encode()).hexdigest())
        path = DEST / f"{op}_{split}.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as handle:
            for row in rows: handle.write(compact(row) + "\n")
        files[path.name] = {"sha256": sha(path), "rows": len(rows),
                            "strata": dict(collections.Counter(x["stratum"] for x in rows)),
                            "languages": dict(collections.Counter(x["language"] for x in rows)),
                            "sources": dict(collections.Counter(x["source"]["dataset_id"] for x in rows))}
    out = {"status": "complete", "experiment_id": cfg["experiment_id"], "config_sha256": sha(CONFIG),
           "dataset_manifest_sha256": sha(manifest_path), "builder_sha256": sha(Path(__file__)), "sources": sources,
           "selection": "seeded hash, per-stratum quotas, one primary group per stratum, token limits; no final test opened",
           "known_train_validation_group_intersection": 0, "files": files, "selection_diagnostics": diagnostics,
           "limitations": cfg["limitations"]}
    (DEST / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_DATA_COMPLETE", json.dumps({name: info["rows"] for name, info in files.items()}), flush=True)


if __name__ == "__main__": main()
