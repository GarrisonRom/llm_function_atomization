#!/usr/bin/env python3
"""Create blind pairs of actual Choose rollouts for AI adjudication.

Selection and presentation do not use the rule reward or target answer.
The source is the previous pilot's candidate_train split only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
DEST = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
COUNT = 24
SEED = "20261116-ai-judge-blind-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(value):
    return hashlib.sha256((SEED + ":" + value).encode()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    data_path = PILOT / "data/choose_candidate_train.jsonl"
    rollout_path = PILOT / "adapters/choose/reinforce/rollouts.jsonl"
    rows = {x["sample_id"]: x for x in map(json.loads, data_path.read_text(encoding="utf8").splitlines())}
    groups = {}
    for item in map(json.loads, rollout_path.read_text(encoding="utf8").splitlines()):
        groups.setdefault(item["sample_id"], []).append(item["response"])
    cases = []
    for sample_id in sorted(groups, key=rank):
        distinct = list(dict.fromkeys(groups[sample_id]))
        if len(distinct) < 2:
            continue
        if sample_id not in rows:
            raise ValueError("Rollout not in candidate_train")
        a, b = distinct[:2]
        if int(rank(sample_id + ":order")[-1], 16) % 2:
            a, b = b, a
        cases.append({"case_id": f"C{len(cases)+1:02d}", "sample_id": sample_id,
                      "instruction": rows[sample_id]["instruction"],
                      "candidate_a": a, "candidate_b": b})
        if len(cases) == COUNT:
            break
    if len(cases) != COUNT:
        raise ValueError(f"Only {len(cases)} usable diverse groups")
    DEST.mkdir(parents=True)
    path = DEST / "blind_cases.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as f:
        for row in cases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"case_count": len(cases), "split": "candidate_train", "selection_seed": SEED,
                "source_train_sha256": digest(data_path), "source_rollouts_sha256": digest(rollout_path),
                "blind_cases_sha256": digest(path),
                "notes": ["Rewards and reference answers are omitted from adjudicator input.",
                          "Samples are from a changing SFT-initialized online policy, grouped by prompt.",
                          "AI annotations require independent human review before being described as human feedback."]}
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("BLIND_CASES_WRITTEN", len(cases), path)


if __name__ == "__main__":
    main()
