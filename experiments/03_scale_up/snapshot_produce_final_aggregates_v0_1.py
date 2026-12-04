#!/usr/bin/env python3
"""Snapshot all finished Produce test conditions using aggregate metrics only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = OUTPUT / "partial_produce_final_aggregates_v0_1.json"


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
        raise ValueError("Final-data manifest is incomplete")
    conditions = manifest["conditions_by_operation"]["produce"]
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError("Invalid frozen Produce conditions")
    results = {}
    expected_n = None
    for condition in conditions:
        source = OUTPUT / "final_results/evaluation/produce" / condition / "metrics.json"
        metric = json.loads(source.read_text(encoding="utf8"))
        if metric.get("status") != "complete" or metric.get("split") != "final_test" or metric.get("operation") != "produce":
            raise ValueError(f"Invalid metrics: {condition}")
        expected_n = metric["n"] if expected_n is None else expected_n
        if metric["n"] != expected_n:
            raise ValueError("Condition sample counts differ")
        groups = metric["groups"]
        overall = groups["overall"]
        if overall["n"] != expected_n:
            raise ValueError("Inconsistent overall sample count")
        selected_groups = {key: value for key, value in groups.items()
                           if key.startswith("task/") or key.startswith("language/")}
        results[condition] = {"overall": overall, "groups": selected_groups,
                              "model_generations": metric["model_generations"],
                              "retry_count": metric["retry_count"], "input_tokens": metric["input_tokens"],
                              "output_tokens": metric["output_tokens"],
                              "generation_limit_count": metric["generation_limit_count"],
                              "wall_seconds_batched": metric["wall_seconds_batched"],
                              "source_metrics_sha256": sha(source)}
    report = {"status": "partial", "operation": "produce", "split": "final_test",
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "n_per_condition": expected_n, "conditions": results,
              "final_data_manifest_sha256": sha(manifest_path), "script_sha256": sha(Path(__file__)),
              "limits": ["Only Produce is summarized; the four-operation test is not complete.",
                         "Proxy scoring requires a strict output format and uses source references or task rules.",
                         "Models, training samples, calls, and compute differ between some conditions.",
                         "The test references were previously sampled by an assistant and are not an untouched blind set.",
                         "Only metrics.json files are read; this snapshot is not human review."]}
    fd, temporary = tempfile.mkstemp(prefix=".produce_aggregate_", suffix=".tmp", dir=DEST.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, DEST)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print("PARTIAL_PRODUCE_AGGREGATES", json.dumps({"conditions": len(results), "n": expected_n,
          "path": str(DEST), "sha256": sha(DEST)}), flush=True)


if __name__ == "__main__":
    main()
