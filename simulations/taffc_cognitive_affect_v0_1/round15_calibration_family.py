#!/usr/bin/env python3
"""Round 15: paired comparison of identity, Platt, and Beta calibration.

The frozen Round-14 simulator is reused without editing it. Each method gets
the same stage seeds and world-generation code; only its probability map differs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import round14_calibrated_predictive_cusum as r14
import round8_gated_memory as r8

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "run_20261129_round15_calibration_family"
METHODS = ("identity", "platt", "beta")
ROUND15_STAGE_SEEDS = {
    "forecast_calibration": 2026112961,
    "threshold_calibration": 2026112962,
    "rate_calibration": 2026112963,
    "dev": 2026112964,
    "evaluation": 2026112965,
}
FAMILY_METRICS = ("all_pass", "all_accuracy", "immediate_pass", "post_early_pass",
                  "post_late_pass", "brier")
ORIGINAL_FIT = r14.fit_monotone_platt
ORIGINAL_APPLY = r14.apply_calibrator
ACTIVE_METHOD = "identity"
FIT_DETAILS: dict[str, dict] = {}


def fit_beta_calibration(raw_probability: np.ndarray, outcome: np.ndarray):
    """Fit sigma(c + a log(p) - b log(1-p)), a,b >= 0, by Bernoulli NLL."""
    p = np.asarray(raw_probability, dtype=np.float64).reshape(-1)
    y = np.asarray(outcome, dtype=np.float64).reshape(-1)
    valid = np.isfinite(p) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    p, y = p[valid], y[valid]
    if p.size < 2 or np.unique(y).size < 2:
        raise ValueError("Beta calibration requires both binary outcomes")
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    X = np.column_stack((np.ones_like(p), np.log(p), -np.log1p(-p)))
    prevalence = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    x0 = np.array([math.log(prevalence / (1.0 - prevalence)), 1.0, 1.0])

    def objective(theta):
        z = np.clip(X @ theta, -40.0, 40.0)
        # Mean Bernoulli negative log likelihood; logaddexp is stable.
        loss = np.logaddexp(0.0, z) - y * z
        pred = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (pred - y) / y.size
        return float(loss.mean()), grad

    result = minimize(objective, x0, jac=True, method="L-BFGS-B",
                      bounds=((None, None), (0.0, None), (0.0, None)),
                      options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8,
                               "maxls": 50})
    theta = np.asarray(result.x, dtype=np.float64)
    if (not result.success or not np.isfinite(theta).all() or theta[1] < -1e-10
            or theta[2] < -1e-10):
        raise RuntimeError(f"Beta calibration fit failed: {result.message}; params={theta}")
    c, a, b = (float(v) for v in theta)
    details = {"intercept_c": c, "slope_a_log_p": a, "slope_b_neg_log1m_p": b,
               "n_observations": int(y.size), "nll_mean": float(result.fun),
               "optimizer": "scipy.optimize.minimize, L-BFGS-B, analytic gradient",
               "success": bool(result.success), "iterations": int(result.nit),
               "gradient_inf_norm": float(np.max(np.abs(result.jac)))}
    return (c, a, b), details


def fit_active(raw_probability: np.ndarray, outcome: np.ndarray):
    global FIT_DETAILS
    if ACTIVE_METHOD == "identity":
        p = np.asarray(raw_probability, dtype=np.float64)
        y = np.asarray(outcome, dtype=np.float64)
        valid = np.isfinite(p) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        if not valid.any() or np.unique(y[valid]).size < 2:
            raise ValueError("identity calibration diagnostics require both outcomes")
        FIT_DETAILS[ACTIVE_METHOD] = {"parameters": {}, "n_observations": int(valid.sum()),
                                     "fit": "none; identity map"}
        # Round 14 expects a two-coordinate parameter record; apply_active ignores it.
        return (0.0, 1.0)
    if ACTIVE_METHOD == "platt":
        params = ORIGINAL_FIT(raw_probability, outcome)
        FIT_DETAILS[ACTIVE_METHOD] = {"intercept": float(params[0]),
                                     "slope": float(params[1]),
                                     "fit": "Round-14 constrained monotone Platt fit"}
        return params
    if ACTIVE_METHOD == "beta":
        params, details = fit_beta_calibration(raw_probability, outcome)
        FIT_DETAILS[ACTIVE_METHOD] = details
        return params
    raise ValueError(f"unknown method: {ACTIVE_METHOD}")


def apply_active(raw_probability: np.ndarray, params):
    raw = np.clip(np.asarray(raw_probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if ACTIVE_METHOD == "identity":
        return raw
    if ACTIVE_METHOD == "platt":
        return ORIGINAL_APPLY(raw, params)
    if ACTIVE_METHOD == "beta":
        c, a, b = (float(v) for v in params)
        z = np.clip(c + a * np.log(raw) - b * np.log1p(-raw), -40.0, 40.0)
        return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
    raise ValueError(f"unknown method: {ACTIVE_METHOD}")


def run_frozen_round14(method: str, out: Path, args) -> None:
    global ACTIVE_METHOD
    ACTIVE_METHOD = method
    FIT_DETAILS.pop(method, None)
    argv = ["round14_calibrated_predictive_cusum.py", "--out", str(out),
            "--forecast-calibration-episodes", str(args.forecast_calibration_episodes),
            "--threshold-calibration-episodes", str(args.threshold_calibration_episodes),
            "--rate-calibration-episodes", str(args.rate_calibration_episodes),
            "--dev-episodes", str(args.dev_episodes),
            "--evaluation-episodes", str(args.evaluation_episodes),
            "--bootstrap", str(args.bootstrap)]
    old_argv = sys.argv
    old_stage_seeds = r14.STAGE_SEEDS
    r14.fit_monotone_platt = fit_active
    r14.apply_calibrator = apply_active
    r14.STAGE_SEEDS = ROUND15_STAGE_SEEDS.copy()
    try:
        sys.argv = argv
        r14.main()
    finally:
        sys.argv = old_argv
        r14.STAGE_SEEDS = old_stage_seeds
        r14.fit_monotone_platt = ORIGINAL_FIT
        r14.apply_calibrator = ORIGINAL_APPLY

    metadata_path = out / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["round"] = 15
    metadata["title"] = f"Round-15 {method} probability calibration family member"
    metadata["one_changed_submodule"] = (
        "Probability calibration family only: " + method + ". "
        "The frozen Round-14 BOCPD, Page-CUSUM alternative and recurrence, "+
        "episode-FWER threshold protocol, gate, task worlds, and metrics are reused."
    )
    metadata["round15_calibration_family"] = {
        "method": method,
        "formula": {
            "identity": "p_cal=p_raw",
            "platt": "p_cal=sigmoid(c0+c1*logit(p_raw)); c1>=0",
            "beta": "p_cal=sigmoid(c+a*log(p_raw)-b*log(1-p_raw)); a>=0,b>=0",
        }[method],
        "fit_details": FIT_DETAILS[method],
        "runner": Path(__file__).name,
    }
    calibration_path = out / "forecast_calibrator.json"
    calibration_summary = json.loads(calibration_path.read_text(encoding="utf-8"))
    calibration_summary.pop("intercept", None)
    calibration_summary.pop("slope", None)
    calibration_summary["method"] = method
    calibration_summary["formula"] = metadata["round15_calibration_family"]["formula"]
    calibration_summary["fit_details"] = FIT_DETAILS[method]
    calibration_summary["fit"] = FIT_DETAILS[method].get("fit", "stable-only calibration")
    calibration_path.write_text(json.dumps(calibration_summary, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    metadata["probability_calibrator"] = calibration_summary
    metadata["round15_runner_sha256"] = sha256_file(Path(__file__))
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    params_path = out / "selected_parameters.json"
    selected = json.loads(params_path.read_text(encoding="utf-8"))
    selected["probability_calibrator"] = {"method": method,
                                           "formula": metadata["round15_calibration_family"]["formula"],
                                           "fit_details": FIT_DETAILS[method]}
    params_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_family_comparisons(root: Path, stage: str, bootstrap: int) -> list[dict]:
    by_method = {}
    for method in METHODS:
        rows = read_csv_rows(root / method / f"{stage}_episode_metrics.csv")
        by_method[method] = {
            (row["scenario"], int(row["episode_id"])): row
            for row in rows if row["method"] == "page_predictive_cusum"
        }
    out = []
    for left_i, left in enumerate(METHODS):
        for right in METHODS[left_i + 1:]:
            common = set(by_method[left]) & set(by_method[right])
            if not common:
                raise ValueError(f"no paired {stage} episodes for {left} vs {right}")
            scenario_diffs = {sid: {} for sid in sorted({key[0] for key in common})}
            for metric_i, metric in enumerate(FAMILY_METRICS):
                diffs_by_scene = {}
                for sid in scenario_diffs:
                    keys = sorted(key for key in common if key[0] == sid)
                    d = np.array([float(by_method[left][key][metric]) -
                                  float(by_method[right][key][metric]) for key in keys],
                                 dtype=np.float64)
                    if not np.isfinite(d).all():
                        raise ValueError(f"nonfinite paired metric {stage}/{left}/{right}/{sid}/{metric}")
                    diffs_by_scene[sid] = d
                    mean, lo, hi = r8.paired_ci(
                        d, 202611291500 + metric_i * 1000 + len(out) * 11, bootstrap)
                    out.append({"stage": stage, "method_a": left, "method_b": right,
                                "scenario": sid, "metric": metric, "difference_a_minus_b": mean,
                                "ci95_low": lo, "ci95_high": hi, "episodes_per_condition": len(d),
                                "independent_unit": "paired episode"})
                mean, lo, hi = r8.macro_ci(
                    diffs_by_scene, 202611292500 + metric_i * 1000 + len(out) * 7, bootstrap)
                out.append({"stage": stage, "method_a": left, "method_b": right,
                            "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                            "difference_a_minus_b": mean, "ci95_low": lo, "ci95_high": hi,
                            "episodes_per_condition": min(map(len, diffs_by_scene.values())),
                            "independent_unit": "paired episode within fixed base world; equal condition weights"})
    return out


def make_family_summary(root: Path, args) -> None:
    rows = []
    for method in METHODS:
        meta = json.loads((root / method / "metadata.json").read_text(encoding="utf-8"))
        for stage in ("dev", "evaluation"):
            for row in read_csv_rows(root / method / f"{stage}_metrics.csv"):
                if row["method"] != "page_predictive_cusum":
                    continue
                rows.append({"calibrator": method, "stage": stage, **row})
    write_csv(root / "family_condition_metrics.csv", rows)
    all_pairs = []
    for stage in ("dev", "evaluation"):
        all_pairs.extend(paired_family_comparisons(root, stage, args.bootstrap))
    write_csv(root / "family_paired_comparisons.csv", all_pairs)
    macro_rows = [r for r in all_pairs if r["scenario"] == "EQUAL_WEIGHT_MACRO"]
    write_csv(root / "family_macro_comparisons.csv", macro_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--forecast-calibration-episodes", type=int, default=512)
    parser.add_argument("--threshold-calibration-episodes", type=int, default=512)
    parser.add_argument("--rate-calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.forecast_calibration_episodes, args.threshold_calibration_episodes,
           args.rate_calibration_episodes, args.dev_episodes,
           args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("invalid stage counts or bootstrap count")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=False)
    status_path = args.out / "status.json"
    stage_counts = {"forecast_calibration": args.forecast_calibration_episodes,
                    "threshold_calibration": args.threshold_calibration_episodes,
                    "rate_calibration": args.rate_calibration_episodes,
                    "dev": args.dev_episodes, "evaluation": args.evaluation_episodes}
    (args.out / "round15_design_snapshot.md").write_text(
        (ROOT / "ROUND15_CALIBRATION_FAMILY_DESIGN.md").read_text(encoding="utf-8"),
        encoding="utf-8")
    (args.out / "round14_source_sha256.txt").write_text(
        sha256_file(Path(r14.__file__)) + "  " + Path(r14.__file__).name + "\n", encoding="utf-8")
    for method in METHODS:
        out = args.out / method
        r14.r1.write_json(status_path, {"state": "running", "method": method,
                                        "stage": "starting", "completed_methods": [
                                            m for m in METHODS if (args.out / m / "status.json").exists() and
                                            json.loads((args.out / m / "status.json").read_text(
                                                encoding="utf-8")).get("state") == "complete"]})
        print(f"ROUND15 START {method}", flush=True)
        run_frozen_round14(method, out, args)
        print(f"ROUND15 COMPLETE {method}", flush=True)
    make_family_summary(args.out, args)
    r14.r1.write_json(args.out / "metadata.json", {
        "round": 15,
        "title": "Paired comparison of identity, Platt, and Beta probability calibration",
        "one_changed_submodule": "Calibration function family; all downstream simulation and detection logic is frozen from Round 14.",
        "methods": list(METHODS), "counts_per_condition": stage_counts,
        "bootstrap_reps": args.bootstrap, "stage_base_seeds": ROUND15_STAGE_SEEDS,
        "round14_code_sha256": sha256_file(Path(r14.__file__)),
        "runner_code_sha256": sha256_file(Path(__file__)),
        "outputs": ["family_condition_metrics.csv", "family_paired_comparisons.csv",
                    "family_macro_comparisons.csv", "identity/", "platt/", "beta/"],
        "statistics": "Episodes are paired within the same scenario; macro estimates equal-weight the eight fixed conditions and use the Round-8 paired bootstrap within four base worlds.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    r14.r1.write_json(status_path, {"state": "complete",
                                    "completed_methods": list(METHODS),
                                    "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out),
                      "methods": list(METHODS)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
