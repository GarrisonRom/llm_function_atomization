#!/usr/bin/env python3
"""Evaluate a Judge-Skill -> Choose-Skill composition on validation cases."""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_eval_v0_2 as evaluator

CONFIG = ROOT / "configs/training/pilot_four_operations_v0_1.json"
PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
DEST = ROOT / "outputs/experiments/skill_composition_v0_2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_text(case):
    return "\n".join(" ".join([c["id"]] + [f"{k}={'null' if v is None else v}" for k, v in c.items() if k != "id"])
                     for c in case["candidates"])


def make_judge_row(row):
    case = row["context"]["case"]
    fields = case["fields"]
    candidates = case["candidates"][:4]
    statements, items = [], []
    for i, candidate in enumerate(candidates):
        field = (fields["cost"], fields["minimum"], fields["maximum"], fields["cost"])[i]
        value = candidate[field]
        if value is None:
            continue
        item_id = f"s{i + 1}"
        statements.append({"item_id": item_id,
                           "text": f"Candidate {candidate['id']} has {field} equal to {value}."})
        items.append({"item_id": item_id, "label": "supported",
                      "evidence": {"candidate_id": candidate["id"], "field": field, "observed": value}})
    if len(statements) != 4:
        return None
    instruction = ("For each statement, compare it with the table. A missing value is unknown. "
                   "For every statement return one line: ITEM|LABEL|CANDIDATE.FIELD|VALUE. "
                   "Use labels supported, contradicted, or insufficient_information; use null for a missing value. "
                   "Return only the four lines.\nTable:\n" + table_text(case) + "\nStatements:\n" +
                   "\n".join(f"{x['item_id']}: {x['text']}" for x in statements))
    return {"sample_id": row["sample_id"] + ":preflight", "operation": "judge", "instruction": instruction,
            "context": {"case": case, "statements": statements, "items": items}}


def generate_condition(model, tokenizer, rows, guidance, max_new_tokens):
    jobs = [{"messages": [{"role": "user", "content": guidance + "\n\n" + row["instruction"]}]} for row in rows]
    outputs = evaluator.generate(model, tokenizer, jobs, max_new_tokens, 8)
    return jobs, outputs


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    validation = [json.loads(x) for x in (PILOT / "data/choose_candidate_validation.jsonl").open(encoding="utf8")]
    selected = []
    for row in sorted(validation, key=lambda x: hashlib.sha256(x["sample_id"].encode()).hexdigest()):
        case = row["context"]["case"]
        if len(case["candidates"]) >= 4 and all(v is not None for c in case["candidates"] for v in c.values()):
            judge_row = make_judge_row(row)
            if judge_row: selected.append((row, judge_row))
    if len(selected) < 8: raise ValueError(f"Only {len(selected)} composable cases")
    selected = selected[:24]
    DEST.mkdir(parents=True)
    (DEST / "data_manifest.json").write_text(json.dumps({"n": len(selected), "source_split": "candidate_validation",
        "source_data_sha256": digest(PILOT / "data/choose_candidate_validation.jsonl"),
        "sample_ids": [x[0]["sample_id"] for x in selected],
        "notes": ["Derived Judge preflight statements from the same validation table.",
                  "No final_test data opened."]}, indent=2) + "\n", encoding="utf8")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    base.eval()
    choose_rows = [x[0] for x in selected]
    choose_adapter = PILOT / "adapters/choose/sft/adapter"
    judge_adapter = PILOT / "adapters/judge/sft/adapter"
    choose_model = PeftModel.from_pretrained(base, choose_adapter, is_trainable=False).eval()
    direct_dest = DEST / "direct_choose_skill"
    evaluator.do_condition(choose_model, tokenizer, choose_rows, "choose", "sft_skill", cfg, direct_dest)
    direct = [json.loads(x) for x in (direct_dest / "predictions.jsonl").open(encoding="utf8")]
    base = choose_model.unload(); base.eval()
    judge_model = PeftModel.from_pretrained(base, judge_adapter, is_trainable=False).eval()
    judge_rows = [x[1] for x in selected]
    _, judge_outputs = generate_condition(judge_model, tokenizer, judge_rows, evaluator.GUIDANCE["judge"], 160)
    base = judge_model.unload(); base.eval()
    choose_model = PeftModel.from_pretrained(base, choose_adapter, is_trainable=False).eval()
    passed_rows, passed_indices, judge_records = [], [], []
    for i, ((row, judge_row), output) in enumerate(zip(selected, judge_outputs, strict=True)):
        score = evaluator.evaluate(judge_row, output["text"])
        passed = bool(score["strict_success"])
        judge_records.append({"sample_id": row["sample_id"], "judge_output": output["text"],
                              "preflight_score": score, "preflight_pass": passed})
        if passed:
            enriched = dict(row)
            enriched["instruction"] = row["instruction"] + "\nVerified preflight judgments:\n" + output["text"]
            passed_rows.append(enriched); passed_indices.append(i)
    choice_jobs, choice_outputs = generate_condition(choose_model, tokenizer, passed_rows, evaluator.GUIDANCE["choose"], 32) if passed_rows else ([], [])
    retry_jobs, retry_indices = [], []
    for local_i, (row, output) in enumerate(zip(passed_rows, choice_outputs, strict=True)):
        passed, feedback = evaluator.skill_check(row, output["text"])
        if not passed:
            retry_jobs.append({"messages": choice_jobs[local_i]["messages"] + [
                {"role": "assistant", "content": output["text"]},
                {"role": "user", "content": "Check feedback: " + feedback + " Reconsider the task and return the required final output only."}]})
            retry_indices.append(local_i)
    retry_outputs = evaluator.generate(choose_model, tokenizer, retry_jobs, 32, 8) if retry_jobs else []
    for local_i, retry in zip(retry_indices, retry_outputs, strict=True):
        original = choice_outputs[local_i]
        retry["input_tokens"] += original["input_tokens"]
        retry["output_tokens"] += original["output_tokens"]
        choice_outputs[local_i] = retry
    choice_by_index = {idx: output for idx, output in zip(passed_indices, choice_outputs, strict=True)}
    records, totals = [], collections.Counter(); in_tokens = sum(x["input_tokens"] for x in judge_outputs); out_tokens = sum(x["output_tokens"] for x in judge_outputs)
    for i, (row, _) in enumerate(selected):
        j = judge_records[i]; output = choice_by_index.get(i)
        if output is None:
            final = "ABSTAIN|unknown"; score = evaluator.evaluate(row, final); score["composition_fail_closed"] = True
        else:
            final = output["text"]; score = evaluator.evaluate(row, final); score["composition_fail_closed"] = False
            score["choice_verifier_pass"] = evaluator.skill_check(row, final)[0]
            in_tokens += output["input_tokens"]; out_tokens += output["output_tokens"]
        if output is None: score["choice_verifier_pass"] = False
        totals.update({k: int(v) for k, v in score.items() if isinstance(v, (bool, int))})
        records.append({"sample_id": row["sample_id"], "judge_output": j["judge_output"],
                        "preflight_pass": j["preflight_pass"], "final_output": final, "score": score})
    metrics = {"operation": "judge_then_choose", "n": len(selected),
               "strict_success_count": totals["strict_success"], "strict_success_rate": totals["strict_success"] / len(selected),
               "preflight_pass_count": len(passed_rows), "preflight_pass_rate": len(passed_rows) / len(selected),
               "fail_closed_count": totals["composition_fail_closed"], "downstream_choose_count": len(passed_rows),
               "model_generations": len(judge_outputs) + len(choice_outputs) + len(retry_outputs), "input_tokens": in_tokens,
               "output_tokens": out_tokens, "source_data_sha256": digest(PILOT / "data/choose_candidate_validation.jsonl"),
               "adapters": {"judge": "pilot_four_operations_v0_1/adapters/judge/sft", "choose": "pilot_four_operations_v0_1/adapters/choose/sft"},
               "choice_retries": len(retry_outputs),
               "notes": ["Judge and Choose each receive their own Skill guidance; passed judgments are appended to the choice input.",
                         "A failed Judge preflight returns ABSTAIN|unknown and blocks downstream selection.",
                         "Choose uses the same verifier plus one retry as direct_choose_skill; Judge has no retry.",
                         "Direct baseline is saved in direct_choose_skill; one seed and a small derived validation subset."]}
    direct_scores = {x["sample_id"]: bool(x["score"]["strict_success"]) for x in direct}
    metrics["direct_strict_success_count"] = sum(direct_scores.values())
    metrics["paired_composition_wins"] = sum(r["score"]["strict_success"] and not direct_scores[r["sample_id"]] for r in records)
    metrics["paired_direct_wins"] = sum(direct_scores[r["sample_id"]] and not r["score"]["strict_success"] for r in records)
    (DEST / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    with (DEST / "predictions.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for record in records: f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("COMPOSITION_COMPLETE", json.dumps(metrics), flush=True)


if __name__ == "__main__": main()
