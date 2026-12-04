#!/usr/bin/env python3
"""Summarize paired contrasts for individual operations already completed."""
import argparse
import json
from pathlib import Path

import numpy as np
import summarize_paired_v0_1 as paired

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=paired.OPS)
    args = parser.parse_args()
    base = OUTPUT / "evaluation" / args.operation
    rng = np.random.default_rng(20261115)
    report = {"status": "complete", "operation": args.operation, "split": "candidate_validation", "comparisons": {},
              "limitations": ["Automatic proxies, one training seed, and exploratory repeated comparisons.",
                              "Intervals resample examples, not independent training runs; p-values are unadjusted."]}
    for a, b in paired.PAIRS:
        paths = [base / condition / "predictions.jsonl" for condition in (a, b)]
        if not all(path.exists() for path in paths):
            continue
        left, right = [[json.loads(line) for line in path.open(encoding="utf8")] for path in paths]
        if [row["sample_id"] for row in left] != [row["sample_id"] for row in right]:
            raise ValueError(f"ID mismatch: {a}/{b}")
        groups = {"overall": list(range(len(left)))}
        for index, row in enumerate(left):
            groups.setdefault("task/" + row["task_kind"], []).append(index)
        report["comparisons"][a + "_minus_" + b] = {
            name: paired.compare([bool(left[i]["score"]["proxy_success"]) for i in indices],
                                 [bool(right[i]["score"]["proxy_success"]) for i in indices], rng, 10000)
            for name, indices in groups.items()}
    destination = OUTPUT / f"paired_{args.operation}_validation_v0_1.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
