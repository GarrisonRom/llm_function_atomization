#!/usr/bin/env python3
"""Evaluate a local LLM judge on generated *training* answers, against a rule.

This is an automated diagnostic, not human feedback. The source reference is
shown only to the judge, never to the candidate-generating policy.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_train_v0_1 as common

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PATTERN = re.compile(r"^\s*(CORRECT|INCORRECT)\s*\|\s*(.+)\s*$", re.I | re.S)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    DEST = OUTPUT / f"local_ai_judge_{args.operation}"
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    source = OUTPUT / "nlft_data" / args.operation / "examples.jsonl"
    manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
    if common.digest(source) != manifest["examples_sha256"]: raise ValueError("Candidate data hash mismatch")
    records = [json.loads(line) for line in source.open(encoding="utf8")]
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    jobs = []
    for row in records:
        prompt = ("You are checking a candidate answer against the provided reference. "
                  "First compare both the decision and reason when present. "
                  "Return one line CORRECT|reason or INCORRECT|reason. Explain briefly.\n\nTask:\n"
                  + row["instruction"] + "\n\nReference answer:\n" + row["standard_answer"]
                  + "\n\nCandidate answer:\n" + row["output"])
        jobs.append({"messages": [{"role": "user", "content": prompt}]})
    local_cfg = dict(cfg); local_cfg["eval_max_new_tokens"] = 96
    outputs = evaluation.generate(model, tok, jobs, local_cfg)
    counts = collections.Counter(); per_kind = collections.defaultdict(collections.Counter); judgments = []
    for row, out in zip(records, outputs, strict=True):
        match = PATTERN.fullmatch(out["text"])
        label = None if match is None else match.group(1).upper() == "CORRECT"
        for counter in (counts, per_kind[row["task_kind"]]):
            counter["n"] += 1; counter["parse_valid"] += label is not None
            counter["agrees_with_reference_rule"] += label == row["correct"] if label is not None else False
            counter["rule_correct"] += bool(row["correct"])
            counter["ai_correct"] += label is True
        judgments.append({"sample_id": row["sample_id"], "task_kind": row["task_kind"], "candidate": row["output"],
            "ai_verdict": "unknown" if label is None else "correct" if label else "incorrect",
            "ai_explanation": None if match is None else match.group(2).strip(), "raw_judge_output": out["text"],
            "rule_correct": bool(row["correct"]), "rule_vs_ai_agreement": None if label is None else label == row["correct"],
            "judge_model": cfg["model"], "judge_reference_visible": True, "human_review_status": "pending"})
    DEST.mkdir(parents=True)
    with (DEST / "judgments.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in judgments: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"status": "complete", "operation": args.operation, "model": cfg["model"], "input_candidate_data_sha256": common.digest(source),
        "script_sha256": common.digest(Path(__file__)), "overall": dict(counts),
        "by_task_kind": {k: dict(v) for k, v in per_kind.items()},
        "input_tokens": sum(x["input_tokens"] for x in outputs), "output_tokens": sum(x["output_tokens"] for x in outputs),
        "limitations": ["A small local model is the judge, not the stronger Codex assistant or a human.",
                        "Reference answers were shown to the judge; rule agreement measures this narrow comparison only.",
                        "Judge rationale accuracy is not verified; source labels remain unreviewed.",
                        "These AI judgments may be used for RLAIF if a predeclared reward diagnostic gate passes."]}
    (DEST / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("LOCAL_AI_JUDGE_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__": main()
