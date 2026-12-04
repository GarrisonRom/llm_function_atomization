#!/usr/bin/env python3
"""Evaluate a continued adapter on the unchanged development view only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_train_v0_1 as common
import train_continued_dpo_v0_1 as training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", choices=training.OPS, required=True)
    parser.add_argument("--method", choices=training.METHODS, required=True)
    args = parser.parse_args()
    cfg = json.loads(training.CONFIG.read_text(encoding="utf8"))
    manifest = json.loads((training.LARGER / "data/manifest.json").read_text(encoding="utf8"))
    source = training.LARGER / "data" / f"{args.operation}_candidate_validation.jsonl"
    adapter = training.OUTPUT / "adapters" / args.operation / args.method
    result = json.loads((adapter / "result.json").read_text(encoding="utf8"))
    if (manifest["config_sha256"] != common.digest(training.CONFIG) or
            manifest["files"][source.name]["sha256"] != common.digest(source)):
        raise ValueError("Validation data/config mismatch")
    if (result.get("status") != "complete" or result.get("method") != args.method or
            result.get("protocol_sha256") != common.digest(training.PROTOCOL)):
        raise ValueError("Adapter is incomplete or from a different protocol")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation IDs")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = PeftModel.from_pretrained(base, adapter / "adapter", is_trainable=False).eval()
    evaluation.CONFIG = training.CONFIG
    evaluation.OUTPUT = training.OUTPUT
    os.environ.pop("FUNCTIONAL_ATOMS_EVAL_SPLIT", None)
    evaluation.evaluate_condition(model, tokenizer, rows, cfg, args.operation, args.method)


if __name__ == "__main__":
    main()
