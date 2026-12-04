#!/usr/bin/env python3
"""Evaluate Prompt, Skill and SFT conditions on frozen candidate validation."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as common
import safe_code_verifier_v0_10 as safe_code

CONFIG = ROOT / "configs/training/scale_four_operations_v0_1.json"
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
GUIDANCE = {
    "span": "Locate the shortest exact answer span in the passage and copy it faithfully.",
    "number": "Work through the arithmetic, verify it, then return only the final number.",
    "table_judge": "Check each claim separately against its cited table field. Give the value and a short explanation.",
    "anli_judge": "Compare each claim to the material independently; do not treat neutral as false. Explain each label.",
    "scifact_judge": "Compare each claim to its linked abstract and cite relevant sentence IDs.",
    "table_choice": "Check each candidate against all three limits; apply the missing-value and tie-breaking rules.",
    "mcq": "Read the question and all candidates before selecting the best candidate ID.",
    "python": "Compare the specification with the function, repair it, and check the public examples.",
    "redact": "Replace only the indicated span once; preserve every other character of the passage.",
}
LINE_TABLE = re.compile(r"^(s\d+)\|(supported|contradicted|insufficient_information)\|([A-F])\.([a-z_]+)\|(null|-?\d+)\|(.+)$", re.I)
LINE_ANLI = re.compile(r"^(s\d+)\|(entailment|contradiction|neutral)\|(.+)$", re.I)
LINE_SCI = re.compile(r"^(s\d+)\|(supported|refuted)\|(.+)$", re.I)
CLAIM = re.compile(r"Candidate ([A-F]) has ([a-z_]+) equal to (-?\d+)\.")
CHOICE = re.compile(r"^(?:[A-F]|ABSTAIN)\|(eligible|none|unknown)$", re.I)
NUMBER = re.compile(r"^[+-]?(?:\d[\d,]*)(?:\.\d+)?$")


def lines(text, pattern):
    found = {}
    for line in text.strip().splitlines():
        match = pattern.fullmatch(line.strip())
        if not match: return {}
        parts = match.groups(); key = parts[0].lower()
        if key in found: return {}
        found[key] = parts[1:]
    return found


def number(text):
    text = text.strip()
    if not NUMBER.fullmatch(text): return None
    try: return Decimal(text.replace(",", ""))
    except InvalidOperation: return None


def code_text(text):
    match = re.fullmatch(r"\s*```(?:python)?\s*\n(.*?)```\s*", text, re.S | re.I)
    return (match.group(1) if match else text).strip()


def check_code(text, tests):
    try: return bool(safe_code.verify(code_text(text), tests)["all_passed"])
    except Exception: return False


def parse_table_choice(text):
    text = text.strip()
    return tuple(text.upper().split("|")) if CHOICE.fullmatch(text) else None


def infer_table(case):
    f, limits = case["fields"], case["limits"]
    eligible = []; unknown = False
    for c in case["candidates"]:
        values = [c[f["cost"]], c[f["minimum"]], c[f["maximum"]]]
        checks = [None if values[0] is None else values[0] <= limits["maximum_cost"],
                  None if values[1] is None else values[1] >= limits["minimum_requirement"],
                  None if values[2] is None else values[2] <= limits["maximum_requirement"]]
        if False in checks: continue
        if None in checks: unknown = True
        else: eligible.append(c)
    if unknown: return ("ABSTAIN", "UNKNOWN")
    if not eligible: return ("ABSTAIN", "NONE")
    return (min(eligible, key=lambda c: (c[f["cost"]], c["id"]))["id"], "ELIGIBLE")


def score(row, text):
    kind, ctx = row["task_kind"], row["context"]
    result = {"format_valid": False, "proxy_success": False}
    if kind == "span":
        normalize = lambda x: " ".join(x.strip().strip('"\'').casefold().split())
        answer = text.strip().strip('"\'')
        result["format_valid"] = bool(answer) and answer in ctx["passage"]
        result["proxy_success"] = any(normalize(answer) == normalize(x) for x in ctx["answers"])
    elif kind == "number":
        parsed = number(text)
        result["format_valid"] = parsed is not None
        result["proxy_success"] = parsed is not None and parsed == number(ctx["answer"])
    elif kind == "table_choice":
        parsed = parse_table_choice(text)
        result["format_valid"] = parsed is not None
        result["proxy_success"] = parsed == (ctx["decision"], ctx["reason"].upper())
    elif kind == "mcq":
        parsed = text.strip()
        result["format_valid"] = parsed in ctx["ids"]
        result["proxy_success"] = parsed == ctx["answer"]
    elif kind == "python":
        result["public_pass"] = check_code(text, ctx["public_tests"])
        result["hidden_pass"] = check_code(text, ctx["hidden_tests"])
        result["format_valid"] = result["public_pass"]
        result["proxy_success"] = result["public_pass"] and result["hidden_pass"]
    elif kind == "redact":
        result["format_valid"] = bool(text)
        result["proxy_success"] = text == ctx["original"].replace(ctx["old"], ctx["replacement"], 1)
    elif kind == "table_judge":
        parsed = lines(text, LINE_TABLE); items = ctx["items"]
        result["format_valid"] = set(parsed) == {x["item_id"].lower() for x in items}
        result["items_total"] = len(items); result["labels_correct"] = result["citations_correct"] = result["joint_correct"] = 0
        result["rationale_nonempty"] = 0
        for expected in items:
            fields = parsed.get(expected["item_id"].lower())
            if not fields: continue
            label, candidate, field, value, why = fields
            ev = expected["evidence"]
            evidence = (candidate.upper() == ev["candidate_id"] and field.lower() == ev["field"].lower()
                        and (None if value.lower() == "null" else int(value)) == ev["observed"])
            label_ok = label.lower() == expected["label"]
            result["labels_correct"] += label_ok; result["citations_correct"] += evidence
            result["joint_correct"] += label_ok and evidence
            result["rationale_nonempty"] += bool(why.strip())
        result["proxy_success"] = bool(result["format_valid"] and result["joint_correct"] == len(items))
    elif kind == "anli_judge":
        parsed = lines(text, LINE_ANLI); items = ctx["items"]
        result["format_valid"] = set(parsed) == {x["item_id"].lower() for x in items}
        result["items_total"] = len(items); result["labels_correct"] = result["rationale_nonempty"] = 0
        for expected in items:
            fields = parsed.get(expected["item_id"].lower())
            if fields:
                result["labels_correct"] += fields[0].lower() == expected["label"].lower()
                result["rationale_nonempty"] += bool(fields[1].strip())
        result["proxy_success"] = bool(result["format_valid"] and result["labels_correct"] == len(items))
    elif kind == "scifact_judge":
        parsed = lines(text, LINE_SCI); items = ctx["items"]
        result["format_valid"] = set(parsed) == {x["item_id"].lower() for x in items}
        result["items_total"] = len(items); result["labels_correct"] = result["citations_correct"] = result["joint_correct"] = 0
        for expected in items:
            fields = parsed.get(expected["item_id"].lower())
            if not fields: continue
            label, citations = fields
            selected = {x.strip().lower() for x in citations.split(",")}
            allowed = [{(expected["material_id"] + "." + x).lower() for x in group} for group in expected["evidence_sets"]]
            label_ok, evidence = label.lower() == expected["label"], selected in allowed
            result["labels_correct"] += label_ok; result["citations_correct"] += evidence; result["joint_correct"] += label_ok and evidence
        result["proxy_success"] = bool(result["format_valid"] and result["joint_correct"] == len(items))
    else: raise ValueError(f"Unsupported task kind {kind}")
    return result


def skill_check(row, text):
    """Only inspect provided input or public tests; never use validation labels."""
    kind, ctx = row["task_kind"], row["context"]
    if kind == "span": return bool(text) and text.strip().strip('"\'') in ctx["passage"], "Copy a nonempty exact span from the passage."
    if kind == "number": return number(text) is not None, "Return a numeric value only."
    if kind == "mcq": return text.strip() in ctx["ids"], "Return one candidate ID only."
    if kind == "table_choice": return parse_table_choice(text) == infer_table(ctx["case"]), "The output failed a rule check of the supplied table and constraints."
    if kind == "python": return check_code(text, ctx["public_tests"]), "The output did not pass the public examples or supported syntax check."
    if kind == "redact": return text == ctx["original"].replace(ctx["old"], ctx["replacement"], 1), "The output failed the single replacement or character preservation check."
    if kind == "table_judge":
        parsed = lines(text, LINE_TABLE); statements = ctx["statements"]
        if set(parsed) != {x["item_id"].lower() for x in statements}: return False, "Return one correctly formatted line for every claim."
        candidates = {c["id"]: c for c in ctx["case"]["candidates"]}
        for statement in statements:
            match = CLAIM.fullmatch(statement["text"])
            if not match: return False, "A claim cannot be checked against the table."
            cid, field, stated = match.groups(); label, candidate, cited_field, observed, why = parsed[statement["item_id"].lower()]
            actual = candidates[cid][field]
            expected_label = "insufficient_information" if actual is None else ("supported" if actual == int(stated) else "contradicted")
            if (candidate.upper() != cid or cited_field.lower() != field.lower() or
                    (None if observed.lower() == "null" else int(observed)) != actual or label.lower() != expected_label or not why.strip()):
                return False, "At least one label or cited field/value failed a check against the table."
        return True, "ok"
    if kind == "anli_judge":
        parsed = lines(text, LINE_ANLI)
        return set(parsed) == {x["item_id"].lower() for x in ctx["items"]}, "Return each item, an allowed label, and a nonempty rationale."
    if kind == "scifact_judge":
        parsed = lines(text, LINE_SCI); ids = {x["item_id"].lower() for x in ctx["items"]}
        allowed = {(m["material_id"] + "." + s["id"]).lower() for m in ctx["materials"] for s in m["sentences"]}
        citations_ok = all({x.strip().lower() for x in fields[1].split(",")} <= allowed for fields in parsed.values())
        return set(parsed) == ids and citations_ok, "Return every item with an allowed label and existing sentence IDs."
    raise ValueError(kind)


def generate(model, tokenizer, jobs, cfg):
    results = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i]["messages"][0]["content"]))
    for start in range(0, len(order), cfg["eval_batch_size"]):
        indices = order[start:start + cfg["eval_batch_size"]]
        chats = [tokenizer.apply_chat_template(jobs[i]["messages"], tokenize=False,
                 add_generation_prompt=True, enable_thinking=False) for i in indices]
        batch = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=cfg["eval_max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        tails = generated[:, batch["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(tails, skip_special_tokens=True)
        for i, local in enumerate(indices):
            values = tails[i].tolist()
            n = values.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in values else len(values)
            results[local] = {"text": texts[i].strip(), "input_tokens": int(batch["attention_mask"][i].sum()),
                              "output_tokens": n, "hit_generation_limit": tokenizer.eos_token_id not in values}
    return results


def evaluate_condition(model, tokenizer, rows, cfg, operation, condition):
    dest = OUTPUT / "evaluation" / operation / condition
    if dest.exists(): raise FileExistsError(dest)
    use_skill = condition.endswith("skill")
    jobs = [{"messages": [{"role": "user", "content": ("Skill: " + GUIDANCE[r["task_kind"]] + "\n\n" if use_skill else "") + r["instruction"]}]} for r in rows]
    start = time.perf_counter()
    first = generate(model, tokenizer, jobs, cfg)
    retry_jobs = []; retry_indices = []
    if use_skill:
        for i, (row, initial) in enumerate(zip(rows, first, strict=True)):
            passed, feedback = skill_check(row, initial["text"])
            if not passed:
                retry_indices.append(i)
                retry_jobs.append({"messages": jobs[i]["messages"] + [{"role": "assistant", "content": initial["text"]},
                    {"role": "user", "content": "Check feedback: " + feedback + " Reconsider and return the requested output only."}]})
    retries = generate(model, tokenizer, retry_jobs, cfg) if retry_jobs else []
    retry_map = dict(zip(retry_indices, retries, strict=True))
    outputs = []; per = collections.defaultdict(collections.Counter)
    for i, (row, initial) in enumerate(zip(rows, first, strict=True)):
        final = retry_map.get(i, initial); evaluation = score(row, final["text"])
        record = {"sample_id": row["sample_id"], "stratum": row["stratum"], "language": row["language"],
                  "task_kind": row["task_kind"], "first_output": initial["text"], "final_output": final["text"],
                  "retry_used": i in retry_map, "score": evaluation}
        outputs.append(record)
        for key in ("overall", row["stratum"], "language/" + row["language"], "task/" + row["task_kind"]):
            per[key]["n"] += 1
            for field, value in evaluation.items():
                if isinstance(value, (bool, int)): per[key][field] += int(value)
    totals = list(first) + list(retries)
    metrics = {"status": "complete", "operation": operation, "condition": condition, "split": "candidate_validation",
        "n": len(rows), "model_generations": len(totals), "retry_count": len(retries),
        "scorer_sha256": common.digest(Path(__file__)), "config_sha256": common.digest(CONFIG),
        "generation": "greedy; Qwen chat template with thinking disabled",
        "input_tokens": sum(x["input_tokens"] for x in totals), "output_tokens": sum(x["output_tokens"] for x in totals),
        "generation_limit_count": sum(x["hit_generation_limit"] for x in totals),
        "wall_seconds_batched": time.perf_counter() - start, "max_new_tokens": cfg["eval_max_new_tokens"],
        "groups": {k: dict(v) for k, v in sorted(per.items())},
        "notes": ["Proxy scores depend on source references or synthetic rules, not independent human review.",
                  "ANLI rationales are only checked for nonempty text; semantic adequacy is not scored.",
                  "Table selection and redaction Skill checkers can compute the expected answer from the input."]}
    metrics["split"] = os.environ.get("FUNCTIONAL_ATOMS_EVAL_SPLIT", "candidate_validation")
    dest.mkdir(parents=True)
    with (dest / "predictions.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in outputs: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (dest / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_EVAL", operation, condition, json.dumps({"n": len(rows), "overall": metrics["groups"]["overall"],
          "model_generations": metrics["model_generations"], "wall_seconds_batched": metrics["wall_seconds_batched"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--conditions", nargs="+", default=["base", "base_skill", "sft", "sft_skill"],
                        choices=("base", "base_skill", "sft", "sft_skill"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    manifest = json.loads((OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
    path = OUTPUT / "data" / f"{args.operation}_candidate_validation.jsonl"
    if manifest["config_sha256"] != common.digest(CONFIG) or manifest["files"][path.name]["sha256"] != common.digest(path):
        raise ValueError("Validation data or configuration hash mismatch")
    for condition in args.conditions:
        if (OUTPUT / "evaluation" / args.operation / condition).exists(): raise FileExistsError(condition)
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = base; loaded = False
    for condition in args.conditions:
        needs_adapter = condition.startswith("sft")
        if loaded and not needs_adapter: base = model.unload().eval(); model = base; loaded = False
        if needs_adapter and not loaded:
            folder = OUTPUT / "adapters" / args.operation / "sft"
            if json.loads((folder / "result.json").read_text(encoding="utf8"))["status"] != "complete": raise ValueError("Incomplete adapter")
            model = PeftModel.from_pretrained(base, folder / "adapter", is_trainable=False).eval(); loaded = True
        evaluate_condition(model, tokenizer, rows, cfg, args.operation, condition)


if __name__ == "__main__": main()
