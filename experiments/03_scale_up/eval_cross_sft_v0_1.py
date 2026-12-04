#!/usr/bin/env python3
"""Evaluate one operation's SFT adapter on another operation's frozen view."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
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
    parser.add_argument("--adapter-operation", required=True, choices=OPS)
    args = parser.parse_args()
    if args.operation == args.adapter_operation:
        raise ValueError("The within-operation SFT result already exists")
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    source = data / f"{args.operation}_{args.split}.jsonl"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["files"][source.name]["sha256"]:
        raise ValueError("Frozen input hash mismatch")
    adapter = OUTPUT / "adapters" / args.adapter_operation / "sft"
    if json.loads((adapter / "result.json").read_text(encoding="utf8"))["status"] != "complete":
        raise ValueError("Incomplete adapter")
    condition = f"cross_{args.adapter_operation}_sft"
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    if (result_root / "evaluation" / args.operation / condition).exists():
        raise FileExistsError(condition)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = PeftModel.from_pretrained(base, adapter / "adapter", is_trainable=False).eval()
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    evaluation.OUTPUT = result_root
    os.environ["FUNCTIONAL_ATOMS_EVAL_SPLIT"] = args.split
    evaluation.evaluate_condition(model, tokenizer, rows, cfg, args.operation, condition)


if __name__ == "__main__":
    main()
