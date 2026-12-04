#!/usr/bin/env python3
"""Compare 1.7B and 8B judgments on the same natural and synthetic records."""
from __future__ import annotations

import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "outputs/experiments"
STRONG = E / "strong_ai_feedback_qwen3_8b_v0_1"
PRIOR = STRONG / "run_control_v0_1/state.json"
OUT = STRONG / "paired_judge_comparison_v0_1"
CONTROL = OUT / "run_control_v0_1"
OPS = ("produce", "judge", "choose", "change")


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("PAIRED_JUDGE_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_unique(path):
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    result = {x["sample_id"]: x for x in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate IDs: {path}")
    return result


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A paired-judge analysis already holds the lock")
    stage = "waiting_for_strong_judge"
    try:
        state("waiting", stage)
        while True:
            value = json.loads(PRIOR.read_text(encoding="utf8")) if PRIOR.exists() else {}
            if value.get("status") == "complete":
                break
            if value.get("status") == "failed":
                raise RuntimeError(f"Strong-judge experiment failed: {value.get('detail')}")
            pid = value.get("pid")
            if value.get("status") in ("waiting", "running") and isinstance(pid, int) and not Path(f"/proc/{pid}").exists():
                raise RuntimeError(f"Strong-judge supervisor {pid} disappeared")
            time.sleep(30)
        stage = "compare"
        state("running", stage)
        destination = OUT / "summary.json"
        if destination.exists():
            if json.loads(destination.read_text(encoding="utf8")).get("status") != "complete":
                raise ValueError("Existing paired summary is incomplete")
            state("complete", "reused")
            return
        sources = (("natural", E / "scale_four_operations_v0_1/nlft_data",
                    E / "scale_four_operations_v0_1", STRONG / "natural", 512),
                   ("synthetic", E / "balanced_synthetic_nlft_v0_1/nlft_data",
                    E / "balanced_synthetic_ai_feedback_v0_1", STRONG, 2048))
        summary = {"status": "complete", "operations": {}, "limitations": [
            "References are rules/source labels, not human judgments; explanation semantics remain unverified.",
            "Natural error counts can be very small; synthetic error detection may overstate real-world performance.",
            "Both judges share a model family and saw the reference; improvements are not proof of human preference."]}
        for scope, source_root, weak_root, strong_root, expected_count in sources:
            summary["operations"][scope] = {}
            for op in OPS:
                source = source_root / op / "examples.jsonl"
                weak_path = weak_root / f"local_ai_judge_{op}/judgments.jsonl"
                strong_path = strong_root / f"local_ai_judge_{op}/judgments.jsonl"
                records, weak, strong = load_unique(source), load_unique(weak_path), load_unique(strong_path)
                if len(records) != expected_count or set(records) != set(weak) or set(records) != set(strong):
                    raise ValueError(f"Candidate ID mismatch: {scope}/{op}")
                counts = collections.Counter()
                for key, row in records.items():
                    a, b = weak[key], strong[key]
                    if any(mark["candidate"] != row["output"] or mark["rule_correct"] != row["correct"] for mark in (a, b)):
                        raise ValueError(f"Candidate content mismatch: {scope}/{op}/{key}")
                    av, bv = a["ai_verdict"], b["ai_verdict"]
                    if av not in ("correct", "incorrect", "unknown") or bv not in ("correct", "incorrect", "unknown"):
                        raise ValueError(f"Unexpected verdict: {key}")
                    true_verdict = "correct" if row["correct"] else "incorrect"
                    a_right, b_right = av == true_verdict, bv == true_verdict
                    counts["n"] += 1
                    counts["rule_error"] += not row["correct"]
                    counts["both_agree_with_rule"] += a_right and b_right
                    counts["only_weak_agrees_with_rule"] += a_right and not b_right
                    counts["only_strong_agrees_with_rule"] += b_right and not a_right
                    counts["neither_agrees_with_rule"] += not a_right and not b_right
                    if not row["correct"]:
                        counts["weak_errors_detected"] += av == "incorrect"
                        counts["strong_errors_detected"] += bv == "incorrect"
                    counts["weak_unknown"] += av == "unknown"
                    counts["strong_unknown"] += bv == "unknown"
                    counts["weak_predicted_error"] += av == "incorrect"
                    counts["strong_predicted_error"] += bv == "incorrect"
                summary["operations"][scope][op] = {"counts": dict(counts), "source_sha256": sha(source),
                    "weak_judgments_sha256": sha(weak_path), "strong_judgments_sha256": sha(strong_path)}
        with destination.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print("PAIRED_JUDGE_SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
