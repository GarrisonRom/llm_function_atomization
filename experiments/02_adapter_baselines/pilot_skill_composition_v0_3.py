#!/usr/bin/env python3
"""Exercise registry-backed skills with an explicit needs-review outcome."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
sys.path.insert(0, str(ROOT / "src/assembly"))
import pilot_eval_v0_2 as evaluator
import pilot_skill_composition_v0_1 as prior
from skill_registry_v0_2 import DEFAULT_SKILLS

PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
DEST = ROOT / "outputs/experiments/skill_composition_v0_3"
CONFIG = ROOT / "configs/training/pilot_four_operations_v0_1.json"


def start_messages(row, guidance):
    return [{"role": "user", "content": guidance + "\n\n" + row["instruction"]}]


def run_choose(model, tokenizer, rows, guidance):
    """A failed final verifier returns needs_review, never an inferred task abstention."""
    jobs = [{"messages": start_messages(row, guidance)} for row in rows]
    outputs = evaluator.generate(model, tokenizer, jobs, 32, 8) if jobs else []
    retry_jobs, indices = [], []
    for i, (row, out) in enumerate(zip(rows, outputs, strict=True)):
        passed, feedback = evaluator.skill_check(row, out["text"])
        if not passed:
            retry_jobs.append({"messages": jobs[i]["messages"] + [
                {"role": "assistant", "content": out["text"]},
                {"role": "user", "content": "Check feedback: " + feedback +
                 " Reconsider the task and return the required final output only."}]})
            indices.append(i)
    retries = evaluator.generate(model, tokenizer, retry_jobs, 32, 8) if retry_jobs else []
    retry_map = dict(zip(indices, retries, strict=True))
    records = []
    for i, (row, first) in enumerate(zip(rows, outputs, strict=True)):
        last = retry_map.get(i, first)
        verified = evaluator.skill_check(row, last["text"])[0]
        score = evaluator.evaluate(row, last["text"])
        records.append({"sample_id": row["sample_id"],
                        "status": "verified" if verified else "needs_review",
                        "verified_output": last["text"] if verified else None,
                        "raw_final_output": last["text"], "first_output": first["text"],
                        "retry_used": i in retry_map, "score": score,
                        "input_tokens": first["input_tokens"] + (retry_map[i]["input_tokens"] if i in retry_map else 0),
                        "output_tokens": first["output_tokens"] + (retry_map[i]["output_tokens"] if i in retry_map else 0)})
    return records


def metrics(records, *, judge_outputs=()):
    return {"n": len(records), "verified_count": sum(r["status"] == "verified" for r in records),
            "needs_review_count": sum(r["status"] == "needs_review" for r in records),
            "verified_correct_count": sum(r["status"] == "verified" and r["score"]["strict_success"] for r in records),
            "raw_strict_success_count": sum(r["score"]["strict_success"] for r in records),
            "model_generations": len(judge_outputs) + sum(1 + r.get("retry_used", False) for r in records if r.get("choice_ran", True)),
            "input_tokens": sum(r["input_tokens"] for r in records) + sum(x["input_tokens"] for x in judge_outputs),
            "output_tokens": sum(r["output_tokens"] for r in records) + sum(x["output_tokens"] for x in judge_outputs)}


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    judge_skill, choose_skill = DEFAULT_SKILLS.compose(["judge_table_evidence", "choose_constrained"])
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    source = PILOT / "data/choose_candidate_validation.jsonl"
    validation = [json.loads(x) for x in source.open(encoding="utf8")]
    selected = []
    for row in sorted(validation, key=lambda x: hashlib.sha256(x["sample_id"].encode()).hexdigest()):
        case = row["context"]["case"]
        if len(case["candidates"]) >= 4 and all(v is not None for c in case["candidates"] for v in c.values()):
            judge_row = prior.make_judge_row(row)
            if judge_row: selected.append((row, judge_row))
    selected = selected[:24]
    if len(selected) < 8: raise ValueError("Insufficient eligible validation cases")
    DEST.mkdir(parents=True)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    choose_path = PILOT / "adapters/choose/sft/adapter"
    judge_path = PILOT / "adapters/judge/sft/adapter"
    model = PeftModel.from_pretrained(base, choose_path, is_trainable=False).eval()
    direct = run_choose(model, tok, [x[0] for x in selected], choose_skill.guidance)
    base = model.unload().eval()
    model = PeftModel.from_pretrained(base, judge_path, is_trainable=False).eval()
    judge_jobs = [{"messages": start_messages(row, judge_skill.guidance)} for _, row in selected]
    judge_outputs = evaluator.generate(model, tok, judge_jobs, 160, 8)
    base = model.unload().eval()
    model = PeftModel.from_pretrained(base, choose_path, is_trainable=False).eval()
    passed_rows, passed_ids = [], []
    for (row, judge_row), output in zip(selected, judge_outputs, strict=True):
        if evaluator.evaluate(judge_row, output["text"])["strict_success"]:
            enriched = dict(row)
            enriched["instruction"] = row["instruction"] + "\nVerified preflight judgments:\n" + output["text"]
            passed_rows.append(enriched); passed_ids.append(row["sample_id"])
    chosen = {r["sample_id"]: r for r in run_choose(model, tok, passed_rows, choose_skill.guidance)}
    combined = []
    for (row, judge_row), out in zip(selected, judge_outputs, strict=True):
        rec = chosen.get(row["sample_id"])
        if rec is None:
            rec = {"sample_id": row["sample_id"], "status": "needs_review", "verified_output": None,
                   "raw_final_output": None, "first_output": None, "retry_used": False,
                   "choice_ran": False, "score": {"strict_success": False}, "input_tokens": 0, "output_tokens": 0}
        else: rec["choice_ran"] = True
        rec["judge_output"] = out["text"]
        rec["judge_preflight_pass"] = evaluator.evaluate(judge_row, out["text"])["strict_success"]
        combined.append(rec)
    summary = {"status": "complete", "split": "candidate_validation", "direct": metrics(direct),
               "combined": metrics(combined, judge_outputs=judge_outputs), "judge_preflight_pass_count": len(passed_ids),
               "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "registry_skill_names": [judge_skill.name, choose_skill.name],
               "limitations": ["Toy table preflight uses automatically generated statements.",
                   "Choose verifier derives the correct result from the input table.",
                   "No human feedback or final test set is used."]}
    for name, records in (("direct", direct), ("combined", combined)):
        with (DEST / f"{name}_predictions.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for rec in records: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (DEST / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("REGISTRY_SKILL_COMPOSITION", json.dumps(summary), flush=True)


if __name__ == "__main__": main()
