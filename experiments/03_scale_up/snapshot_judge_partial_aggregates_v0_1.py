#!/usr/bin/env python3
"""Snapshot finished Judge test conditions and existing relaxed diagnostics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = OUTPUT / "partial_judge_final_aggregates_v0_1.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest_path = OUTPUT / "final_data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if manifest.get("status") != "complete":
        raise ValueError("Incomplete test manifest")
    declared = manifest["conditions_by_operation"]["judge"]
    if not declared or len(declared) != len(set(declared)):
        raise ValueError("Invalid frozen Judge conditions")
    results = {}
    expected_n = None
    for condition in declared:
        path = OUTPUT / "final_results/evaluation/judge" / condition / "metrics.json"
        if not path.exists():
            continue
        metric = json.loads(path.read_text(encoding="utf8"))
        if metric.get("status") != "complete" or metric.get("split") != "final_test" or metric.get("operation") != "judge":
            raise ValueError(f"Invalid Judge metric: {condition}")
        expected_n = metric["n"] if expected_n is None else expected_n
        if metric["n"] != expected_n or metric["groups"]["overall"]["n"] != expected_n:
            raise ValueError("Condition sample counts differ")
        entry = {"overall": metric["groups"]["overall"],
                 "groups": {key: value for key, value in metric["groups"].items()
                            if key.startswith("task/") or key.startswith("language/")},
                 "model_generations": metric["model_generations"], "retry_count": metric["retry_count"],
                 "input_tokens": metric["input_tokens"], "output_tokens": metric["output_tokens"],
                 "wall_seconds_batched": metric["wall_seconds_batched"], "source_metrics_sha256": sha(path)}
        diagnostic = OUTPUT / "judge_relaxed_diagnostic/final_test" / condition / "metrics.json"
        if diagnostic.exists():
            relaxed = json.loads(diagnostic.read_text(encoding="utf8"))
            if relaxed.get("status") != "complete" or relaxed.get("split") != "final_test":
                raise ValueError(f"Invalid relaxed diagnostic: {condition}")
            entry["relaxed_diagnostic"] = {"groups": relaxed["groups"], "sha256": sha(diagnostic)}
        results[condition] = entry
    if not {"base", "base_skill", "sft"}.issubset(results):
        raise ValueError("Expected completed conditions are missing")
    report = {"status": "partial", "operation": "judge", "split": "final_test",
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "n_per_condition": expected_n, "declared_conditions": declared, "conditions": results,
              "final_data_manifest_sha256": sha(manifest_path), "script_sha256": sha(Path(__file__)),
              "limits": ["Not all frozen Judge conditions have necessarily finished.",
                         "Only aggregate metrics and predeclared relaxed diagnostics are read.",
                         "Scoring verifies format and labels/citations but not semantic correctness of explanations.",
                         "Test task mix is dominated by synthetic table cases; natural-text strata are very small.",
                         "Project test references were previously sampled by an assistant; not an untouched blind test."]}
    fd, temporary = tempfile.mkstemp(prefix=".judge_partial_", suffix=".tmp", dir=DEST.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, DEST)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print("PARTIAL_JUDGE_AGGREGATES", json.dumps({"n": expected_n, "conditions": sorted(results),
          "path": str(DEST), "sha256": sha(DEST)}), flush=True)


if __name__ == "__main__":
    main()
