#!/usr/bin/env python3
"""Compare two local judges on identical naturally generated train responses."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OUTPUT = ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1/natural"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_unique(path):
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    result = {row["sample_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate sample ID: {path}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    op = parser.parse_args().operation
    source = PRIMARY / "nlft_data" / op / "examples.jsonl"
    weak_path = PRIMARY / f"local_ai_judge_{op}/judgments.jsonl"
    strong_path = OUTPUT / f"local_ai_judge_{op}/judgments.jsonl"
    records, weak, strong = read_unique(source), read_unique(weak_path), read_unique(strong_path)
    if set(records) != set(weak) or set(records) != set(strong) or len(records) != 512:
        raise ValueError("Natural diagnostic sample IDs differ")
    reports = {}; paired = collections.Counter()
    for name, marks in (("qwen3_1_7b", weak), ("qwen3_8b", strong)):
        counts = collections.Counter()
        for key, row in records.items():
            mark = marks[key]
            if mark["candidate"] != row["output"] or mark["rule_correct"] != row["correct"]:
                raise ValueError(f"Candidate mismatch: {key}")
            verdict = mark["ai_verdict"]
            if verdict not in ("correct", "incorrect", "unknown"):
                raise ValueError(f"Unexpected verdict: {key}")
            counts["n"] += 1
            counts["parse_valid"] += verdict != "unknown"
            counts["rule_errors"] += not row["correct"]
            counts["ai_errors"] += verdict == "incorrect"
            counts["true_errors_detected"] += verdict == "incorrect" and not row["correct"]
            counts["agreement"] += (verdict == "correct" and row["correct"]) or (verdict == "incorrect" and not row["correct"])
        reports[name] = {"counts": dict(counts), "parse_rate": counts["parse_valid"] / counts["n"],
                         "agreement_with_rule": counts["agreement"] / counts["n"],
                         "rule_error_recall": counts["true_errors_detected"] / counts["rule_errors"] if counts["rule_errors"] else None,
                         "rule_error_precision": counts["true_errors_detected"] / counts["ai_errors"] if counts["ai_errors"] else None}
    for key in records:
        paired[f"weak_{weak[key]['ai_verdict']}__strong_{strong[key]['ai_verdict']}"] += 1
    result = {"status": "complete", "operation": op, "judges": reports, "paired_verdicts": dict(paired),
              "source_sha256": sha(source), "weak_judgments_sha256": sha(weak_path),
              "strong_judgments_sha256": sha(strong_path), "script_sha256": sha(Path(__file__)),
              "limitations": ["Source/program reference is an unreviewed proxy; results are not human preferences.",
                              "Natural candidate errors are rare in some operations, so recall is highly uncertain.",
                              "Rationale correctness and statistical significance are not assessed."]}
    path = OUTPUT / f"local_ai_judge_{op}/comparison_v0_1.json"
    with path.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("STRONG_NATURAL_COMPARISON", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
