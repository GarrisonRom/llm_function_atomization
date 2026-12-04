#!/usr/bin/env python3
"""Evaluate the base+Skill guidance without its checker-triggered retries."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_v0_1 as evaluation

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    parser.add_argument("--operation", required=True, choices=OPS)
    args = parser.parse_args()
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    source = data / f"{args.operation}_{args.split}.jsonl"
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["files"][source.name]["sha256"]:
        raise ValueError("Frozen data mismatch")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    adjusted = []
    for row in rows:
        item = dict(row)
        item["instruction"] = "Skill: " + evaluation.GUIDANCE[row["task_kind"]] + "\n\n" + row["instruction"]
        adjusted.append(item)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    evaluation.OUTPUT = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    os.environ["FUNCTIONAL_ATOMS_EVAL_SPLIT"] = args.split
    evaluation.evaluate_condition(model, tokenizer, adjusted, cfg, args.operation, "base_guidance_prompt")
    skill_path = evaluation.OUTPUT / "evaluation" / args.operation / "base_skill/predictions.jsonl"
    own_path = evaluation.OUTPUT / "evaluation" / args.operation / "base_guidance_prompt/predictions.jsonl"
    skill = [json.loads(line) for line in skill_path.open(encoding="utf8")]
    own = [json.loads(line) for line in own_path.open(encoding="utf8")]
    if [row["sample_id"] for row in skill] != [row["sample_id"] for row in own]:
        raise ValueError("Prompt and Skill sample IDs differ")
    mismatches = [a["sample_id"] for a, b in zip(skill, own, strict=True) if a["first_output"] != b["first_output"]]
    destination = own_path.parent / "first_call_comparison.json"
    destination.write_text(json.dumps({"status": "complete", "n": len(own), "first_call_text_mismatches": len(mismatches),
        "mismatch_ids": mismatches, "limitation": "Nonzero mismatches may reflect numerical nondeterminism or infrastructure changes."}, indent=2) + "\n", encoding="utf8")
    print("PROMPT_PARITY_COMPLETE", args.split, args.operation, "first_call_mismatches", len(mismatches), flush=True)


if __name__ == "__main__":
    main()
