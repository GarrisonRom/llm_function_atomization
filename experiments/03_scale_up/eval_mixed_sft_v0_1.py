#!/usr/bin/env python3
"""Evaluate the mixed adapter using the existing frozen scoring contracts."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_train_v0_1 as common

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    parser.add_argument("--operations", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--conditions", nargs="+", choices=("mixed_sft", "mixed_sft_skill"),
                        default=("mixed_sft", "mixed_sft_skill"))
    args = parser.parse_args()
    if len(args.operations) != len(set(args.operations)) or len(args.conditions) != len(set(args.conditions)):
        raise ValueError("Operation and condition arguments must be unique")
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    adapter = OUTPUT / "adapters/mixed/sft"
    if json.loads((adapter / "result.json").read_text(encoding="utf8"))["status"] != "complete":
        raise ValueError("Mixed adapter is incomplete")
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    if manifest["config_sha256"] != common.digest(evaluation.CONFIG):
        raise ValueError("Data/config mismatch")
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    for op in args.operations:
        for condition in args.conditions:
            if (result_root / "evaluation" / op / condition).exists():
                raise FileExistsError(f"Existing mixed result: {op}/{condition}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = PeftModel.from_pretrained(base, adapter / "adapter", is_trainable=False).eval()
    evaluation.OUTPUT = result_root
    os.environ["FUNCTIONAL_ATOMS_EVAL_SPLIT"] = args.split
    for op in args.operations:
        name = f"{op}_{args.split}.jsonl"
        source = data / name
        if manifest["files"][name]["sha256"] != common.digest(source):
            raise ValueError(f"Frozen data hash mismatch: {name}")
        rows = [json.loads(line) for line in source.open(encoding="utf8")]
        for condition in args.conditions:
            evaluation.evaluate_condition(model, tokenizer, rows, cfg, op, condition)
    print("MIXED_EVALUATION_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
