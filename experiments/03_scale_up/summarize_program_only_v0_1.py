#!/usr/bin/env python3
"""Compare program and model results on the same eligible validation cases."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    program_root = OUTPUT / "program_only" / args.split
    program_metrics = json.loads((program_root / "metrics.json").read_text(encoding="utf8"))
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    summary = {}
    for op in OPS:
        rows = [json.loads(line) for line in (program_root / f"{op}_predictions.jsonl").open(encoding="utf8")]
        ids = {row["sample_id"] for row in rows}
        summary[op] = {"program": {"n": len(rows), "proxy_success": sum(row["score"]["proxy_success"] for row in rows),
                                   "model_generations": 0}, "models": {}}
        for folder in sorted((result_root / "evaluation" / op).glob("*")):
            path = folder / "predictions.jsonl"
            if not path.exists() or not ids:
                continue
            predictions = [json.loads(line) for line in path.open(encoding="utf8")]
            selected = [row for row in predictions if row["sample_id"] in ids]
            if len(selected) != len(ids) or {row["sample_id"] for row in selected} != ids:
                raise ValueError(f"Model predictions differ from program sample IDs: {op}/{folder.name}")
            by_task = collections.defaultdict(collections.Counter)
            for row in selected:
                for key in ("overall", row["stratum"]):
                    by_task[key]["n"] += 1
                    by_task[key]["proxy_success"] += bool(row["score"]["proxy_success"])
                    by_task[key]["model_generations"] += 1 + bool(row["retry_used"])
            summary[op]["models"][folder.name] = {key: dict(value) for key, value in by_task.items()}
    report = {"status": "complete", "split": args.split, "operations": summary,
              "program_protocol_sha256": program_metrics["protocol_sha256"],
              "limitations": ["Only program-eligible synthetic tasks are included.",
                              "Reference and rationale quality remain provisional.",
                              "Program development cost and runtime are not quantified by model call counts."]}
    destination = program_root / "comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("PROGRAM_COMPARISON_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
