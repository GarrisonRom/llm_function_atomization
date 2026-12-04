#!/usr/bin/env python3
"""Evaluate one predetermined larger-model condition on the frozen project test."""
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

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/larger_scale_protocol_v0_3.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--condition", required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    manifest = json.loads((OUTPUT / "final_data/manifest.json").read_text(encoding="utf8"))
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest["config_sha256"] != sha(CONFIG) or manifest["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Frozen test config/protocol mismatch")
    if args.condition not in manifest["conditions_by_operation"][args.operation]:
        raise ValueError("Condition not frozen")
    source = OUTPUT / "final_data" / f"{args.operation}_final_test.jsonl"
    if sha(source) != manifest["files"][source.name]["sha256"]:
        raise ValueError("Test view hash mismatch")
    method = "sft" if args.condition == "sft_skill" else args.condition
    adapter = OUTPUT / "adapters" / args.operation / method
    if json.loads((adapter / "result.json").read_text(encoding="utf8"))["status"] != "complete":
        raise ValueError("Adapter not complete")
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = PeftModel.from_pretrained(base, adapter / "adapter", is_trainable=False).eval()
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    evaluation.CONFIG = CONFIG
    evaluation.OUTPUT = OUTPUT / "final_results"
    os.environ["FUNCTIONAL_ATOMS_EVAL_SPLIT"] = "final_test"
    evaluation.evaluate_condition(model, tok, rows, cfg, args.operation, args.condition)


if __name__ == "__main__":
    main()
