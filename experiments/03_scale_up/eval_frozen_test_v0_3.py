#!/usr/bin/env python3
"""Evaluate every predeclared condition on a single frozen final-test view."""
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
PROTOCOL = ROOT / "experiments/03_scale_up/freeze_test_protocol_v0_2.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--conditions", nargs="+", help="Resume only these already frozen conditions")
    args = parser.parse_args()
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    manifest = json.loads((OUTPUT / "final_data/manifest.json").read_text(encoding="utf8"))
    source = OUTPUT / "final_data" / f"{args.operation}_final_test.jsonl"
    if (manifest["protocol_sha256"] != common.digest(PROTOCOL) or manifest["config_sha256"] != common.digest(evaluation.CONFIG)
            or manifest["files"][source.name]["sha256"] != common.digest(source)):
        raise ValueError("Final data, protocol or config mismatch")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    final_root = OUTPUT / "final_results"
    frozen_conditions = manifest["conditions_by_operation"][args.operation]
    if frozen_conditions[:len(protocol["conditions"])] != protocol["conditions"]:
        raise ValueError("Frozen conditions differ from protocol")
    conditions = args.conditions or frozen_conditions
    if len(conditions) != len(set(conditions)) or not set(conditions) <= set(frozen_conditions):
        raise ValueError("Requested conditions are not a unique subset of the frozen protocol")
    for condition in conditions:
        if (final_root / "evaluation" / args.operation / condition).exists(): raise FileExistsError(condition)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    # Reuse the frozen scorer and prompts, but write to an isolated result root.
    evaluation.OUTPUT = final_root
    os.environ["FUNCTIONAL_ATOMS_EVAL_SPLIT"] = "final_test"
    model = base; active = None
    for condition in conditions:
        method = None if condition.startswith("base") else "sft" if condition.startswith("sft") else condition
        if active != method:
            if active is not None: base = model.unload().eval(); model = base; active = None
            if method is not None:
                folder = OUTPUT / "adapters" / args.operation / method
                if json.loads((folder / "result.json").read_text(encoding="utf8"))["status"] != "complete":
                    raise ValueError(f"Incomplete adapter: {method}")
                model = PeftModel.from_pretrained(base, folder / "adapter", is_trainable=False).eval(); active = method
        evaluation.evaluate_condition(model, tokenizer, rows, cfg, args.operation, condition)
    print("FINAL_OPERATION_COMPLETE", args.operation, flush=True)


if __name__ == "__main__": main()
