#!/usr/bin/env python3
"""Prepare an auditable exploratory manifest; no semantic approval is implied."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OPS = ("produce", "judge", "choose", "change")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def keyhash(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def canonical(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return " ".join(unicodedata.normalize("NFKC", raw).split())


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def lines(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                yield line_number, json.loads(line)


def held(cfg):
    folder = ROOT / cfg["sources"]["hold_index"]
    result_ids, result_keys, files = set(), set(), {}
    for path in sorted(folder.glob("*.parquet")):
        schema = pq.read_schema(path)
        col = cfg["known_hold_column"]
        if not {"sample_id", "recorded_group_keys", col}.issubset(schema.names):
            raise ValueError(f"missing hold schema in {path}")
        t = pq.read_table(path, columns=["sample_id", "recorded_group_keys", col],
                          filters=[(col, "=", True)])
        for row in t.to_pylist():
            if row["sample_id"]:
                result_ids.add(str(row["sample_id"]))
            result_keys.update(str(k) for k in (row["recorded_group_keys"] or []) if k)
        files[str(path.relative_to(ROOT))] = {"sha256": digest(path), "held_rows": len(t)}
    if not files or not result_ids:
        raise ValueError("no known-hold files or no held sample ids")
    return result_ids, result_keys, files


def helpsteer(row, line):
    op = row.get("operation")
    if op not in OPS or row.get("candidate_split") != "candidate_train":
        return None
    if row.get("scope_flags", {}).get("math_or_puzzle_cue_in_last_user"):
        return None
    raw = row.get("input") or {}
    if op == "produce":
        body = {"instruction": "Respond to the conversation.", "context": raw.get("context")}
    elif op == "judge":
        body = {"instruction": "Evaluate the response using the conversation, explaining the assessment.",
                "context": raw.get("context"), "response": raw.get("response")}
    elif op == "choose":
        body = {"instruction": "Compare the candidate responses and explain the choice.",
                "context": raw.get("context"), "candidates": raw.get("candidates")}
    else:
        body = {"instruction": "Revise the original response using the supplied feedback.",
                "context": raw.get("context"), "original_response": raw.get("original_response"),
                "feedback": raw.get("individual_feedback_original")}
    if any(v is None or v == "" or v == [] for v in body.values()):
        return None
    source = row.get("source") or {}
    return {"sample_id": row.get("sample_id"), "secondary_id": row.get("source_sample_id"),
            "operation": op, "input": body, "target": row.get("target"),
            "group_keys": [row.get("context_group")], "source": source,
            "source_dataset": source.get("dataset_id"), "language": row.get("source_language_field"),
            "task_family": row.get("subtask"), "stratum": "helpsteer:" + op,
            "source_line": line, "quality_status": "source_reference_unreviewed"}


def natural(row, line):
    if row.get("operation") != "choose":
        return None
    prompt = (row.get("input") or {}).get("original_user_request")
    target = (row.get("reference") or {}).get("original_response")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    source = row.get("source") or {}
    return {"sample_id": row.get("sample_id"), "secondary_id": None, "operation": "choose",
            "input": {"instruction": prompt}, "target": target,
            "group_keys": ["natural_source_group:" + str(row.get("source_group"))] if row.get("source_group") else [],
            "source": source, "source_dataset": source.get("dataset_id"), "language": row.get("language_field"),
            "task_family": "keyword_routed_comparison_or_decision", "stratum": "natural_decision:choose",
            "source_line": line, "quality_status": "keyword_routed_reference_unreviewed"}


def master(row, line):
    source = row.get("source") or {}
    dataset = source.get("dataset_id")
    family = row.get("function_id") or ""
    ref = row.get("reference") or {}
    if dataset == "coedit" and family.startswith("coedit_"):
        stratum, target = "master:coedit", ref.get("edited_text")
    elif dataset in ("cnn_dailymail_1_0_subset_v0_7", "dolly_15k") and family == "summarization_given_material":
        stratum, target = "master:" + dataset, ref.get("output_text")
    elif dataset in ("anli", "scifact") and family == "itemized_response_check_" + dataset:
        stratum = "master:" + dataset + "_itemized"
        items = ref.get("items")
        if not isinstance(items, list) or not items:
            return None
        keep = ("item_id", "label", "material_id", "evidence_sets", "source_annotator_reason")
        cleaned = [{k: item[k] for k in keep if item.get(k) is not None} for item in items]
        if any(not item.get("item_id") or not item.get("label") for item in cleaned):
            return None
        target = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    else:
        return None
    return {"sample_id": row.get("sample_id"), "secondary_id": None,
            "operation": row.get("operation"), "input": row.get("input"), "target": target,
            "group_keys": row.get("group_keys"), "source": source,
            "source_dataset": dataset, "language": row.get("language"), "task_family": family,
            "stratum": stratum, "source_line": line, "quality_status": "source_reference_unreviewed"}


class DisjointSet:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg_path = ROOT / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out = ROOT / cfg["output"] / "data_manifest"
    out.mkdir(parents=True, exist_ok=False)
    atomic(out / "status.json", {"status": "loading_holds"})
    hold_ids, hold_keys, hold_files = held(cfg)
    counts = Counter()
    pools = defaultdict(list)
    serial = 0
    input_files = {}
    for source_key, transform in (("helpsteer", helpsteer), ("natural_decision", natural), ("master", master)):
        path = ROOT / cfg["sources"][source_key]
        input_files[str(path.relative_to(ROOT))] = {"sha256": digest(path), "bytes": path.stat().st_size}
        atomic(out / "status.json", {"status": "reading", "source": source_key, "counts": dict(counts)})
        for n, raw in lines(path):
            row = transform(raw, n)
            if row is None:
                counts[source_key + ":not_selected_family_or_scope"] += 1
                continue
            sid, op = row["sample_id"], row["operation"]
            keys = sorted({str(k) for k in (row.get("group_keys") or []) if k})
            if not sid or op not in OPS or not keys or not isinstance(row.get("input"), dict) or not row["input"]:
                counts[source_key + ":missing_required_field"] += 1
                continue
            if not isinstance(row.get("target"), str) or not row["target"].strip():
                counts[source_key + ":missing_target"] += 1
                continue
            if sid in hold_ids or row.get("secondary_id") in hold_ids or hold_keys.intersection(keys):
                counts[source_key + ":known_hold"] += 1
                continue
            row["group_keys"] = keys
            row["source_input_file"] = str(path.relative_to(ROOT))
            stratum = row["stratum"]
            cap = int(cfg["source_caps"][stratum])
            rank = int(keyhash(cfg["seed"], stratum, sid), 16)
            serial += 1
            item = (-rank, serial, row)
            heap = pools[stratum]
            counts[stratum + ":eligible_before_cap"] += 1
            if len(heap) < cap:
                heapq.heappush(heap, item)
            elif rank < -heap[0][0]:
                heapq.heapreplace(heap, item)
            if n % 100000 == 0:
                atomic(out / "status.json", {"status": "reading", "source": source_key,
                                              "source_lines": n, "counts": dict(counts)})
    selected = [entry[2] for pool in pools.values() for entry in pool]
    selected.sort(key=lambda r: (r["sample_id"].encode("utf-8"), r["stratum"]))
    sid_seen = set()
    for row in selected:
        if row["sample_id"] in sid_seen:
            raise ValueError("sample id occurs twice: " + row["sample_id"])
        sid_seen.add(row["sample_id"])
        row["canonical_input_sha256"] = hashlib.sha256(canonical(row["input"]).encode("utf-8")).hexdigest()
    by_task_input = defaultdict(list)
    for idx, row in enumerate(selected):
        by_task_input[(row["operation"], row["canonical_input_sha256"])].append(idx)
    drop = set()
    for indexes in by_task_input.values():
        if len(indexes) < 2:
            continue
        targets = {selected[j]["target"] for j in indexes}
        if len(targets) == 1:
            drop.update(indexes[1:])
            counts["identical_input_and_target_duplicates"] += len(indexes) - 1
        else:
            drop.update(indexes)
            counts["same_input_different_target_hold"] += len(indexes)
    selected = [r for j, r in enumerate(selected) if j not in drop]
    dsu, owners = DisjointSet(len(selected)), {}
    for idx, row in enumerate(selected):
        for k in row["group_keys"] + ["exact_input:" + row["canonical_input_sha256"]]:
            if k in owners:
                dsu.union(idx, owners[k])
            else:
                owners[k] = idx
    components = defaultdict(list)
    for idx in range(len(selected)):
        components[dsu.find(idx)].append(idx)
    for indexes in components.values():
        comp = min((selected[j]["sample_id"] for j in indexes), key=lambda x: x.encode("utf-8"))
        bucket = int(keyhash(cfg["seed"], comp), 16) % 100
        partition = next(name for name, upper in cfg["split_upper_bounds_exclusive"].items() if bucket < upper)
        for idx in indexes:
            selected[idx]["material_group_id"] = comp
            selected[idx]["partition"] = partition
    atomic(out / "status.json", {"status": "tokenizing", "selected_before_token_filter": len(selected),
                                  "components_before_token_filter": len(components), "counts": dict(counts)})
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer has no EOS")
    files = {name: (out / (name + ".jsonl")).open("x", encoding="utf-8", newline="\n")
             for name in cfg["split_upper_bounds_exclusive"]}
    observed_groups = {}
    observed_inputs = {}
    tok_counts = Counter()
    try:
        for idx, row in enumerate(selected):
            user = json.dumps(row["input"], ensure_ascii=False, sort_keys=True, indent=2)
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(row["target"], add_special_tokens=False)
            if len(target_ids) < cfg["min_answer_tokens_excluding_eos"]:
                counts["target_too_short_for_span"] += 1
                continue
            if len(target_ids) > cfg["max_answer_tokens_excluding_eos"]:
                counts["target_too_long"] += 1
                continue
            if len(prompt_ids) + len(target_ids) + 1 > cfg["max_total_tokens_including_eos"]:
                counts["input_plus_target_too_long"] += 1
                continue
            partition, group = row["partition"], row["material_group_id"]
            for mapping, k in ((observed_groups, group), (observed_inputs, row["canonical_input_sha256"])):
                if k in mapping and mapping[k] != partition:
                    raise ValueError("group or exact input crosses partitions")
                mapping[k] = partition
            row["tokenized"] = {"input_ids": prompt_ids + target_ids + [tokenizer.eos_token_id],
                                "prompt_length": len(prompt_ids), "answer_length": len(target_ids),
                                "eos_in_training": True, "eos_in_span": False}
            files[partition].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            tok_counts[partition + "/" + row["operation"]] += 1
            tok_counts["stratum/" + row["stratum"]] += 1
            tok_counts["target_tokens/" + partition] += len(target_ids)
            if idx % 2000 == 0:
                atomic(out / "status.json", {"status": "tokenizing", "processed": idx + 1,
                                              "selected": len(selected), "counts": dict(tok_counts)})
    finally:
        for f in files.values():
            f.close()
    outputs = {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
               for p in sorted(out.glob("*.jsonl"))}
    atomic(out / "manifest.json", {"status": "exploratory_candidates_not_quality_approved",
           "run_id": cfg["run_id"], "config_sha256": digest(cfg_path), "script_sha256": digest(Path(__file__)),
           "input_files": input_files, "known_hold_files": hold_files,
           "known_held_ids": len(hold_ids), "known_held_keys": len(hold_keys),
           "counts": dict(counts), "output_counts": dict(tok_counts), "outputs": outputs,
           "material_groups_after_token_filter": len(observed_groups), "limitations": cfg["limitations"]})
    atomic(out / "status.json", {"status": "complete", "output_counts": dict(tok_counts)})
    print("DATA_MANIFEST_COMPLETE", json.dumps(dict(tok_counts), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
