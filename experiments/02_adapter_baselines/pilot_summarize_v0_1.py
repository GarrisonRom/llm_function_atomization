#!/usr/bin/env python3
"""Cross-check the saved pilot metrics and produce a compact local summary.

Only the pilot's train/validation samples and predictions are opened.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
OPERATIONS = ("produce", "judge", "choose", "change")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = {"split": "candidate_validation", "operations": {}}
    checks = 0
    for op in OPERATIONS:
        data_path = PILOT / "data" / f"{op}_candidate_validation.jsonl"
        ids = {json.loads(line)["sample_id"] for line in data_path.open(encoding="utf8")}
        op_report = {"validation_ids": len(ids), "training": {}, "evaluation": {}}
        for path in sorted((PILOT / "adapters" / op).glob("*/result.json")):
            result = json.loads(path.read_text(encoding="utf8"))
            if result["status"] != "complete":
                raise ValueError(f"Incomplete training: {path}")
            op_report["training"][path.parent.name] = result
        for directory in ("evaluation", "evaluation_extended"):
            for path in sorted((PILOT / directory / op).glob("*/metrics.json")):
                metric = json.loads(path.read_text(encoding="utf8"))
                pred_path = path.with_name("predictions.jsonl")
                predictions = [json.loads(line) for line in pred_path.open(encoding="utf8")]
                predicted_ids = [x["sample_id"] for x in predictions]
                if (len(predictions) != metric["n"] or len(set(predicted_ids)) != len(predicted_ids)
                        or set(predicted_ids) != ids):
                    raise ValueError(f"Prediction ID or count mismatch: {path}")
                if sum(bool(x["score"]["strict_success"]) for x in predictions) != metric["strict_success_count"]:
                    raise ValueError(f"Metric does not match saved scores: {path}")
                op_report["evaluation"][f"{directory}/{path.parent.name}"] = metric
                checks += 1
        report["operations"][op] = op_report
    report["checked_metric_files"] = checks
    report["note"] = "Reconciles saved scores and IDs; does not independently validate the scoring logic."
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        destination = PILOT / "summary_v0_1.json"
        with destination.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(text)
        print("SUMMARY_WRITTEN", destination, "checked_metric_files", checks)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
