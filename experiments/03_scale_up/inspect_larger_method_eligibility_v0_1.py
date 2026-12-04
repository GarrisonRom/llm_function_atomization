#!/usr/bin/env python3
"""Check planned larger-run input counts before the GPU jobs start."""
import collections
import json
from pathlib import Path

root = Path("outputs/experiments/scale_four_operations_v0_2/pair_data")
kinds = {"produce": "number", "judge": "table_judge", "choose": "table_choice", "change": "python"}
for operation, kind in kinds.items():
    path = root / f"{operation}_train.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    feedback = [row for row in rows if row["prompt_tokens"] <= 430 and row["target_tokens"] <= 180]
    policy = [row for row in rows if row["task_kind"] == kind and row["prompt_tokens"] <= 470 and row["target_tokens"] <= 150]
    print("METHOD_ELIGIBILITY", operation, json.dumps({"pairs": len(rows), "feedback_eligible": len(feedback),
          "feedback_by_kind": dict(collections.Counter(row["task_kind"] for row in feedback)),
          "rule_rl_kind": kind, "rule_rl_eligible": len(policy),
          "feedback_target": 2048, "rule_rl_target": 1024}), flush=True)
    if len(feedback) < 2048 or len(policy) < 1024:
        raise ValueError(f"Insufficient examples for the proposed larger-run targets: {operation}")
