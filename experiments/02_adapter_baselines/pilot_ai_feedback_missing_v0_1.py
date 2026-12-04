#!/usr/bin/env python3
"""Add blind cases with missing fields to the AI-feedback pilot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pilot_ai_feedback_prepare_v0_1 as original


def main():
    data_path = original.PILOT / "data/choose_candidate_train.jsonl"
    rollout_path = original.PILOT / "adapters/choose/reinforce/rollouts.jsonl"
    dest = original.DEST / "blind_missing_cases.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    rows = {x["sample_id"]: x for x in map(json.loads, data_path.read_text(encoding="utf8").splitlines())}
    groups = {}
    for item in map(json.loads, rollout_path.read_text(encoding="utf8").splitlines()):
        groups.setdefault(item["sample_id"], []).append(item["response"])
    cases = []
    for sample_id in sorted(groups, key=original.rank):
        distinct = list(dict.fromkeys(groups[sample_id]))
        if len(distinct) < 2 or "=null" not in rows[sample_id]["instruction"]:
            continue
        a, b = distinct[:2]
        if int(original.rank(sample_id + ":order")[-1], 16) % 2:
            a, b = b, a
        cases.append({"case_id": f"M{len(cases)+1:02d}", "sample_id": sample_id,
                      "instruction": rows[sample_id]["instruction"],
                      "candidate_a": a, "candidate_b": b})
    with dest.open("x", encoding="utf8", newline="\n") as f:
        for row in cases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("BLIND_MISSING_CASES", len(cases), dest)


if __name__ == "__main__":
    main()
