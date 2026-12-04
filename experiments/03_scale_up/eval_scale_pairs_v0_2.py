#!/usr/bin/env python3
"""Run matched DPO and winner-SFT adapters on the same validation contracts."""
from __future__ import annotations

import argparse
import json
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--methods", nargs="+", default=("pair_sft", "pair_dpo"),
                        choices=("pair_sft", "pair_dpo", "nlft_auto", "nlft_matched_sft", "rule_rl", "rule_rl_sft", "ai_rl"))
    args = parser.parse_args()
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    output = evaluation.OUTPUT
    manifest = json.loads((output / "data/manifest.json").read_text(encoding="utf8"))
    source = output / "data" / f"{args.operation}_candidate_validation.jsonl"
    if manifest["config_sha256"] != common.digest(evaluation.CONFIG) or manifest["files"][source.name]["sha256"] != common.digest(source):
        raise ValueError("Validation data or config mismatch")
    for method in args.methods:
        if (output / "evaluation" / args.operation / method).exists(): raise FileExistsError(method)
        if json.loads((output / "adapters" / args.operation / method / "result.json").read_text(encoding="utf8"))["status"] != "complete":
            raise ValueError(f"Incomplete adapter: {method}")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for method in args.methods:
        model = PeftModel.from_pretrained(base, output / "adapters" / args.operation / method / "adapter", is_trainable=False).eval()
        evaluation.evaluate_condition(model, tokenizer, rows, cfg, args.operation, method)
        base = model.unload().eval()
    print("SCALE_PAIR_EVAL_COMPLETE", args.operation, flush=True)


if __name__ == "__main__": main()
