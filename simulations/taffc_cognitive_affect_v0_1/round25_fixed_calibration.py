#!/usr/bin/env python3
"""Round 25: fixed-calibration local q pathway intervention."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import round14_calibrated_predictive_cusum as r14
import round24_q_pathway_factorial as r24

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "run_20261129_round25_fixed_calibration"
ROUND24_ROOT = ROOT / "run_20261129_round24_q_pathway_factorial"
ROUND24_BASE = ROUND24_ROOT / "Lfull_Ufull"
EVAL_SEED = 2026120505
SCENARIO_ORDER = r24.ALL_SCENARIO_ORDER


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_q_maps(split_repeats: int):
    lmaps, umaps, specs, source = r24.build_factorial_q_maps(split_repeats)
    return lmaps, umaps, specs, source


def load_fixed_calibration() -> dict:
    selected = json.loads((ROUND24_BASE / "selected_parameters.json").read_text(encoding="utf-8"))
    required = ("alarm_threshold", "gate_gain", "temperature", "probability_calibrator")
    for key in required:
        if key not in selected:
            raise ValueError(f"Round-24 baseline lacks fixed calibration field {key}")
    cal = selected["probability_calibrator"]
    return {
        "alarm_threshold": float(selected["alarm_threshold"]),
        "gate_gain": float(selected["gate_gain"]),
        "temperature": float(selected["temperature"]),
        "calibrator": (float(cal["intercept"]), float(cal["slope"])),
        "source": str((ROUND24_BASE / "selected_parameters.json").relative_to(ROOT)),
        "source_sha256": sha256_file(ROUND24_BASE / "selected_parameters.json"),
    }


def safe_mean(x):
    return float(np.mean(np.asarray(x, dtype=np.float64)))


def run_branch(out: Path, branch: str, args, lmaps, umaps, specs,
               fixed: dict, world_seeds: dict, proxy: np.ndarray, scenarios: dict):
    out.mkdir(parents=True, exist_ok=False)
    r24.UPDATE_RULE = branch
    r24.TARGET_Q_MAP = lmaps
    r24.UTILITY_Q_MAP = umaps
    r24.BRANCH_METADATA = specs
    r24.CALL_COUNTS = {"evaluation": 0}
    r24.STAGE_SEEDS = {"evaluation": EVAL_SEED}
    r24.STAGE_BY_SEED = {EVAL_SEED: "evaluation"}
    r24.ACTION_EXPOSURE_DIAGNOSTICS.clear()
    r24.HMM_STEP_DIAGNOSTICS.clear()
    r14.TEMPERATURE = fixed["temperature"]

    metrics_rows, episode_rows = [], []
    for sid in SCENARIO_ORDER:
        sc = scenarios[sid]
        cfg = r14.sim.Config(episodes=args.evaluation_episodes, horizon=120,
                             seed=EVAL_SEED, bootstrap=args.bootstrap)
        world = r14.r1.make_data(cfg, sc, world_seeds[sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = r24.run_structured_hmm(
            cfg, world, rates,
            alarm_threshold=fixed["alarm_threshold"],
            gate_gain=fixed["gate_gain"],
            calibrator=fixed["calibrator"],
        )
        method = "page_predictive_cusum"
        metrics_rows.append({
            "scenario": sid, "method": method, "episodes": cfg.episodes,
            "world_seed": world_seeds[sid],
            "all_pass": safe_mean(result["all_pass"][0]),
            "all_accuracy": safe_mean(result["all_accuracy"][0]),
            "mean_eta": safe_mean(result["mean_eta"][0]),
            "brier": safe_mean(result["brier"][0]),
            "raw_brier": safe_mean(result["raw_brier"][0]),
            "mean_prediction": safe_mean(result["p0_trace"][0]),
            "mean_raw_prediction": safe_mean(result["raw_p0_trace"][0]),
            "observed_pass_rate": safe_mean(result["passed_trace"][0]),
            "prediction_bias": safe_mean(result["prediction_bias"][0]),
            "raw_prediction_bias": safe_mean(result["raw_prediction_bias"][0]),
            "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
            "episode_any_trigger": safe_mean(result["any_trigger"][0]),
        })
        for ep in range(cfg.episodes):
            episode_rows.append({
                "scenario": sid, "method": method, "episode_id": ep,
                "world_seed": world_seeds[sid],
                "all_pass": float(result["all_pass"][0, ep]),
                "all_accuracy": float(result["all_accuracy"][0, ep]),
                "immediate_pass": float(result["immediate_pass"][0, ep]),
                "post_early_pass": float(result["post_early_pass"][0, ep]),
                "post_late_pass": float(result["post_late_pass"][0, ep]),
                "brier": float(result["brier"][0, ep]),
            })

    expected = len(SCENARIO_ORDER)
    if r24.CALL_COUNTS.get("evaluation") != expected:
        raise RuntimeError(f"scenario schedule mismatch {r24.CALL_COUNTS} != {expected}")
    r24.write_csv(out / "evaluation_metrics.csv", metrics_rows)
    r24.write_csv(out / "evaluation_episode_metrics.csv", episode_rows)
    r24.write_csv(out / "evaluation_action_exposure.csv",
                  [row for row in r24.ACTION_EXPOSURE_DIAGNOSTICS
                   if row["stage"] == "evaluation"])
    r24.write_csv(out / "evaluation_step_metrics.csv",
                  [row for row in r24.HMM_STEP_DIAGNOSTICS
                   if row["stage"] == "evaluation"])
    r14.r1.write_json(out / "selected_parameters.json", {
        **fixed, "round25_branch": branch, "round25_factors": specs[branch],
        "calibration_frozen": True,
    })
    r14.r1.write_json(out / "metadata.json", {
        "round": 25, "title": "Fixed-calibration q pathway intervention",
        "round25_branch": branch, "round25_factors": specs[branch],
        "calibration_frozen": True, "fixed_calibration": fixed,
        "stage_seed": EVAL_SEED, "world_seeds": {"evaluation": world_seeds},
        "evaluation_episodes": args.evaluation_episodes,
        "runner_sha256": sha256_file(Path(__file__)),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--split-repeats", type=int, default=10)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    if not 1 <= args.split_repeats <= 10 or args.evaluation_episodes < 2 or args.bootstrap < 100:
        raise ValueError("invalid split repeats, episodes, or bootstrap")
    fixed = load_fixed_calibration()
    lmaps, umaps, specs, source = load_q_maps(args.split_repeats)
    round24_meta = json.loads((ROUND24_BASE / "metadata.json").read_text(encoding="utf-8"))
    world_seeds = round24_meta["world_seeds"]["evaluation"]
    scenarios = r14.r12.scenario_map()
    _, _, proxy = r14.validate_sources()
    round18_estimates, _ = r24.load_round18_parameter_estimates()
    r24.ESTIMATED_PARAMETER_MAP = {
        p: {"rho": x["rho"], "nu": x["nu"], "source_round": 18, "profile_id": p}
        for p, x in round18_estimates.items()
    }
    args.out.mkdir(parents=True, exist_ok=False)
    design = ROOT / "ROUND25_FIXED_CALIBRATION_DESIGN.md"
    (args.out / "round25_design_snapshot.md").write_text(
        design.read_text(encoding="utf-8"), encoding="utf-8")
    r14.r1.write_json(args.out / "frozen_calibration_snapshot.json", {
        **fixed, "round24_metadata_sha256": sha256_file(ROUND24_BASE / "metadata.json"),
        "q_source": str((ROUND24_ROOT / "q_factorial_maps.json").relative_to(ROOT)),
        "q_source_sha256": sha256_file(ROUND24_ROOT / "q_factorial_maps.json"),
    })
    r14.r1.write_json(args.out / "q_factorial_maps.json", {
        "source_round24_q_file": str((ROUND24_ROOT / "q_factorial_maps.json").relative_to(ROOT)),
        "likelihood_q_maps": lmaps, "utility_q_maps": umaps,
        "branch_specs": specs, "calibration_frozen": True,
    })

    branches = tuple(lmaps)
    for branch in branches:
        r14.r1.write_json(args.out / "status.json", {"state": "running", "branch": branch})
        print(f"ROUND25 START {branch}", flush=True)
        run_branch(args.out / branch, branch, args, lmaps, umaps, specs,
                   fixed, world_seeds, proxy, scenarios)
        print(f"ROUND25 COMPLETE {branch}", flush=True)

    r24.BRANCH_METADATA = specs
    r24.STAGE_SEEDS = {"evaluation": EVAL_SEED}
    r24.STAGE_BY_SEED = {EVAL_SEED: "evaluation"}
    comparison_files = []
    for branch in branches:
        if branch == "Lfull_Ufull":
            continue
        filename = f"{branch}_minus_Lfull_Ufull_evaluation.csv"
        r24.compare_pair(args.out / branch, args.out / "Lfull_Ufull",
                         args.out / filename, branch, "Lfull_Ufull",
                         "evaluation", args.bootstrap)
        comparison_files.append(filename)
    r24.write_factorial_effects(args.out, args.split_repeats, "evaluation",
                                args.bootstrap)
    r14.r1.write_json(args.out / "metadata.json", {
        "round": 25, "title": "Fixed calibration q pathway intervention",
        "branches": list(branches), "calibration_frozen": True,
        "fixed_calibration": fixed,
        "evaluation_episodes": args.evaluation_episodes,
        "bootstrap_reps": args.bootstrap, "stage_seed": EVAL_SEED,
        "world_seeds": world_seeds,
        "q_source_round24": str((ROUND24_ROOT / "q_factorial_maps.json").relative_to(ROOT)),
        "q_source_sha256": sha256_file(ROUND24_ROOT / "q_factorial_maps.json"),
        "comparison_files": comparison_files,
        "factorial_effect_files": ["factorial_effects_evaluation.csv",
                                   "factorial_effects_evaluation_split_summary.csv"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    r14.r1.write_json(args.out / "status.json", {
        "state": "complete", "branches": list(branches),
        "ended_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps({"state": "complete", "out": str(args.out),
                      "branches": list(branches)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

