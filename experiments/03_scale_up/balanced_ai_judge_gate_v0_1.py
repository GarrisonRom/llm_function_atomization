#!/usr/bin/env python3
"""Gate synthetic-candidate AI judgments against their automatic references."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/balanced_synthetic_ai_feedback_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/balanced_synthetic_ai_feedback_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_unique(path):
    result = {}
    with path.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["sample_id"]
            if key in result:
                raise ValueError(f"Duplicate sample ID in {path}: {key}")
            result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", choices=OPS, required=True)
    op = parser.parse_args().operation
    source = OUTPUT / "nlft_data" / op / "examples.jsonl"
    manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
    if digest(source) != manifest["examples_sha256"]:
        raise ValueError("Candidate hash mismatch")
    folder = OUTPUT / f"local_ai_judge_{op}"
    judgments = folder / "judgments.jsonl"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    if metrics["status"] != "complete" or metrics["input_candidate_data_sha256"] != digest(source):
        raise ValueError("Judge result does not match candidate data")
    records, marks = load_unique(source), load_unique(judgments)
    if set(records) != set(marks) or len(records) != 2048:
        raise ValueError("Expected exactly 2048 uniquely linked judgments")
    counts = collections.Counter()
    by_kind = collections.defaultdict(collections.Counter)
    for key, row in records.items():
        mark = marks[key]
        if type(row["correct"]) is not bool or mark["rule_correct"] != row["correct"]:
            raise ValueError(f"Rule reference mismatch: {key}")
        if mark["task_kind"] != row["task_kind"] or mark["candidate"] != row["output"]:
            raise ValueError(f"Judgment content mismatch: {key}")
        verdict = mark["ai_verdict"]
        if verdict not in ("correct", "incorrect", "unknown"):
            raise ValueError(f"Unexpected verdict: {key}")
        for counter in (counts, by_kind[row["task_kind"]]):
            counter["n"] += 1
            counter["parse_valid"] += verdict != "unknown"
            counter["rule_error"] += not row["correct"]
            counter["ai_error"] += verdict == "incorrect"
            counter["true_error_detected"] += verdict == "incorrect" and not row["correct"]
            counter["correct_misclassified_as_error"] += verdict == "incorrect" and row["correct"]
            counter["agreement"] += (verdict == "correct" and row["correct"]) or (verdict == "incorrect" and not row["correct"])
    if counts["rule_error"] != 1024 or counts["n"] != 2048:
        raise ValueError("The diagnostic requires 1024 rule-positive and 1024 rule-negative responses")
    if counts["parse_valid"] != metrics["overall"]["parse_valid"] or counts["agreement"] != metrics["overall"]["agrees_with_reference_rule"]:
        raise ValueError("Judgment counts do not match the judge's metrics")
    observed = {"parse_rate": counts["parse_valid"] / counts["n"],
                "agreement_with_rule": counts["agreement"] / counts["n"],
                "rule_error_recall": counts["true_error_detected"] / counts["rule_error"],
                "rule_error_precision": counts["true_error_detected"] / counts["ai_error"] if counts["ai_error"] else 0.0}
    limits = json.loads(PROTOCOL.read_text(encoding="utf8"))["judge_gate"]
    requirements = {"parse_rate": limits["parse_rate_at_least"],
                    "agreement_with_rule": limits["agreement_with_rule_at_least"],
                    "rule_error_recall": limits["rule_error_recall_at_least"],
                    "rule_error_precision": limits["rule_error_precision_at_least"]}
    checks = {key: observed[key] >= minimum for key, minimum in requirements.items()}
    result = {"status": "complete", "operation": op, "passed": all(checks.values()),
              "checks": checks, "requirements": requirements, "observed": observed,
              "counts": dict(counts), "by_task_kind": {key: dict(value) for key, value in by_kind.items()},
              "candidate_sha256": digest(source), "judgments_sha256": digest(judgments),
              "protocol_sha256": digest(PROTOCOL), "script_sha256": digest(Path(__file__)),
              "limitations": ["Unknown judgments count as disagreement and missed rule errors.",
                              "The judge sees source answers; synthetic errors and rules may not represent natural errors.",
                              "Agreement does not verify explanation quality or human preference."]}
    destination = folder / "judge_gate.json"
    with destination.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("BALANCED_AI_JUDGE_GATE", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
