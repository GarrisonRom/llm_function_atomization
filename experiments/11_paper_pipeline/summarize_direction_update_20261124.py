#!/usr/bin/env python3
"""Audit saved per-step updates of the completed exploratory training run.

This is an update-mechanics audit, not a test of answer quality or transfer.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
RUN = BASE / "fp32_direction_intervention_ari06_suffix_20261124_v2"
DIRECTIONS = BASE / "span_directions_ari06_20261124_v1/directions.npz"
OUT = BASE / "direction_update_audit_20261124_v1"
OPS = ("produce", "judge", "choose", "change")
CONDITIONS = ("ordinary", "joint", "structure_only", "matched_random", "other_function")
OTHER = {"produce": "judge", "judge": "choose", "choose": "change", "change": "produce"}
PARAMETERS, STEPS, ETA = 57344, 128, 0.1


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def norm(x):
    return float(np.linalg.norm(np.asarray(x, dtype=np.float64)))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0 or not math.isfinite(na * nb):
        return None
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def desc(values):
    x = np.asarray(values, dtype=np.float64)
    return {"n": int(len(x)), "min": float(x.min()), "median": float(np.median(x)),
            "max": float(x.max()), "mean": float(x.mean())} if len(x) else None


def main():
    manifest_path = RUN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {f"{op}/{condition}" for op in OPS for condition in CONDITIONS}
    if manifest.get("status") != "complete" or set(manifest.get("completed_arms", [])) != expected:
        raise ValueError("run is not the expected completed 20-arm experiment")
    input_hashes = {"training_manifest_sha256": digest(manifest_path),
                    "directions_sha256": digest(DIRECTIONS),
                    "script_sha256": digest(Path(__file__))}
    with np.load(DIRECTIONS, allow_pickle=False) as data:
        directions = {k: data[k].astype(np.float64) for k in data.files}
    for name, d in directions.items():
        if d.shape != (PARAMETERS,) or not np.isfinite(d).all() or norm(d) == 0:
            raise ValueError("invalid saved direction: " + name)
    OUT.mkdir(parents=True, exist_ok=False)
    summaries, step_count = {}, 0
    detail_path = OUT / "step_audit.jsonl"
    with detail_path.open("x", encoding="utf-8", newline="\n") as out:
        for op in OPS:
            for condition in CONDITIONS:
                arm = f"{op}/{condition}"
                base = RUN / op / condition
                result_path = base / "result.json"
                if digest(result_path) != manifest["results_sha256"][arm]:
                    raise ValueError("result hash mismatch: " + arm)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                log = base / "train_log.jsonl"
                if result.get("status") != "complete" or digest(log) != result["train_log_sha256"]:
                    raise ValueError("train log hash mismatch: " + arm)
                logs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                if len(logs) != STEPS or [r["step"] for r in logs] != list(range(1, STEPS + 1)):
                    raise ValueError("step sequence mismatch: " + arm)
                names = sorted((base / "updates").glob("step_*.npz"))
                if len(names) != STEPS:
                    raise ValueError("saved update count mismatch: " + arm)
                direction_name = None
                if condition == "other_function":
                    direction_name = OTHER[op] + "_joint"
                elif condition != "ordinary":
                    direction_name = op + "_" + condition
                if result.get("direction") != direction_name:
                    raise ValueError("direction name mismatch: " + arm)
                d = directions[direction_name] if direction_name else None
                relative_norm_error, update_cosines, shifts, adam_dir, actual_dir, residuals = [], [], [], [], [], []
                fallbacks = Counter()
                for t, (record, path) in enumerate(zip(logs, names), 1):
                    if path.name != f"step_{t:05d}.npz":
                        raise ValueError("update filename mismatch")
                    with np.load(path, allow_pickle=False) as saved:
                        if set(saved.files) != {"preclip_gradient", "postclip_gradient", "adam_update", "actual_update"}:
                            raise ValueError("update fields mismatch")
                        vals = {k: saved[k] for k in saved.files}
                    if any(v.shape != (PARAMETERS,) or not np.isfinite(v).all() for v in vals.values()):
                        raise ValueError("invalid saved update: " + str(path))
                    adam, actual = vals["adam_update"].astype(np.float64), vals["actual_update"].astype(np.float64)
                    n_adam, n_actual = norm(adam), norm(actual)
                    if n_adam == 0:
                        raise ValueError("zero Adam update needs separate handling")
                    if record["fallback"] is not None:
                        fallbacks[str(record["fallback"])] += 1
                    rel = abs(n_actual - n_adam) / n_adam
                    ac = cosine(adam, actual)
                    shift = norm(actual - adam) / n_adam
                    if condition == "ordinary" or record["fallback"] is not None:
                        expected_update = adam
                    else:
                        v = (1 - ETA) * adam / n_adam + ETA * d
                        if not np.isfinite(v).all() or norm(v) == 0:
                            raise ValueError("invalid mixed update without recorded fallback")
                        expected_update = n_adam * v / norm(v)
                    residual = norm(actual - expected_update) / n_adam
                    cd_before = cosine(adam, d) if d is not None else None
                    cd_after = cosine(actual, d) if d is not None else None
                    relative_norm_error.append(rel)
                    update_cosines.append(ac)
                    shifts.append(shift)
                    residuals.append(residual)
                    if cd_before is not None:
                        adam_dir.append(cd_before)
                        actual_dir.append(cd_after)
                    out.write(json.dumps({"operation": op, "condition": condition, "step": t,
                        "update_sha256": digest(path), "fallback": record["fallback"],
                        "relative_norm_error": rel, "adam_actual_cosine": ac,
                        "relative_update_shift": shift, "adam_direction_cosine": cd_before,
                        "actual_direction_cosine": cd_after, "relative_formula_residual": residual},
                        ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                    step_count += 1
                summaries[arm] = {"steps": len(logs), "direction": direction_name,
                    "fallbacks": dict(fallbacks), "update_norm_relative_difference": desc(relative_norm_error),
                    "adam_actual_cosine": desc(update_cosines), "relative_update_shift": desc(shifts),
                    "adam_direction_cosine": desc(adam_dir), "actual_direction_cosine": desc(actual_dir),
                    "relative_formula_residual": desc(residuals)}
    if digest(manifest_path) != input_hashes["training_manifest_sha256"] or digest(DIRECTIONS) != input_hashes["directions_sha256"]:
        raise ValueError("input changed during audit")
    summary = {"status": "complete_update_mechanics_only", "created_utc": datetime.now(timezone.utc).isoformat(),
        "steps": step_count, "arms": summaries, "inputs": input_hashes, "step_audit_sha256": digest(detail_path),
        "limits": ["Cosines compare saved parameter updates and directions, not answer quality.",
                   "All runs are single seed and use the same prior exploratory data and structures.",
                   "Per-step updates are observed along divergent branches; they are not paired identical model states.",
                   "Saved-update hashes are recorded now; no independent prior hash was saved for each NPZ."]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "arms": len(summaries), "steps": step_count,
                      "summary_sha256": digest(OUT / "summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
