#!/usr/bin/env python3
"""Round 17 diagnostic: structural hidden-Markov mapping Bayes factor."""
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

import round14_calibrated_predictive_cusum as r14
import round16_generalized_cusum as r16
import round8_gated_memory as r8

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "run_20261129_round17_structured_mapping_hmm"
STAGE_SEEDS = {
    "forecast_calibration": 2026112981,
    "threshold_calibration": 2026112982,
    "rate_calibration": 2026112983,
    "dev": 2026112984,
    "evaluation": 2026112985,
}
STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
CALL_COUNTS = {k: 0 for k in STAGE_SEEDS}
HMM_STEP_DIAGNOSTICS: list[dict] = []
STABLE_SCENARIO_ORDER = (
    "stationary_clean__ideal_correct",
    "stationary_clean__historical_sft_proxy",
    "stationary_noisy__ideal_correct",
    "stationary_noisy__historical_sft_proxy",
)
ALL_SCENARIO_ORDER = STABLE_SCENARIO_ORDER + (
    "mid_episode_mapping_shift__ideal_correct",
    "mid_episode_mapping_shift__historical_sft_proxy",
    "mid_episode_shift_noisy__ideal_correct",
    "mid_episode_shift_noisy__historical_sft_proxy",
)
METRICS = ("all_pass", "all_accuracy", "immediate_pass",
           "post_early_pass", "post_late_pass", "brier")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def relabel_hmm_step_metrics(path: Path) -> None:
    """Rename generic CUSUM columns to their exact HMM forecast semantics."""
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rename = {
        "mean_null_probability": "mean_hmm_alt_calibrated_forecast",
        "mean_raw_probability": "mean_hmm_alt_raw_forecast",
        "mean_alt_probability": "mean_hmm_null_forecast",
        "mean_llr_increment": "mean_hmm_log_bf_increment",
        "mean_signal": "mean_hmm_clipped_cumulative_log_bf",
    }
    updated = []
    for row in rows:
        if row.get("method") == "page_predictive_cusum":
            for old, new in rename.items():
                row[new] = row.pop(old, "")
        updated.append(row)
    write_csv(path, updated)


def write_round16_branch_diagnostics(out: Path) -> None:
    """Persist per-step/per-episode traces collected by the Round-16 runner."""
    write_csv(out / "round16_alternative_step_diagnostics.csv", r16.STEP_DIAGNOSTICS)
    evaluation = candidate_episode_rows(out, "evaluation")
    enriched = []
    for row in r16.EPISODE_DIAGNOSTICS:
        if row["stage"] == "evaluation":
            key = (row["scenario"], int(row["episode_id"]))
            if key not in evaluation:
                raise ValueError(f"missing evaluation episode for Round-16 diagnostic {key}")
            metrics = evaluation[key]
            row = {**row, "all_pass": float(metrics["all_pass"]),
                   "all_accuracy": float(metrics["all_accuracy"]),
                   "mean_eta": float(metrics["mean_eta"]),
                   "brier": float(metrics["brier"]),
                   "episode_any_trigger": metrics["episode_any_trigger"]}
        enriched.append(row)
    write_csv(out / "round16_alternative_episode_diagnostics.csv", enriched)


def scenario_parameters(cfg) -> tuple[str, dict]:
    """Supply only exogenous diagnostic parameters in a frozen scenario order.

    The detector never inspects drift flags, hidden goals, or switch labels.
    Scenario names only select the known generative reliability/noise values.
    """
    stage = STAGE_BY_SEED.get(int(cfg.seed))
    if stage is None:
        raise ValueError(f"unrecognized Round-17 stage seed {cfg.seed}")
    if stage in ("forecast_calibration", "threshold_calibration"):
        ids = STABLE_SCENARIO_ORDER
    else:
        ids = ALL_SCENARIO_ORDER
    ix = CALL_COUNTS[stage]
    if ix >= len(ids):
        raise RuntimeError(f"too many scenario calls in stage {stage}")
    CALL_COUNTS[stage] += 1
    sid = ids[ix]
    base_id = sid.split("__", 1)[0]
    sc = r14.r12.sim.BASE_SCENARIOS[base_id]
    return sid, {"rho": float(sc["reliability"]),
                 "nu": float(sc["transition_noise"])}


def run_structured_hmm(cfg, world, rates: np.ndarray, alarm_threshold: float,
                       gate_gain: float = r14.GATE_GAIN,
                       calibrator: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """Compare a static map HMM against a hazard-switching cyclic-map HMM."""
    if not np.isfinite(alarm_threshold) or alarm_threshold < 0:
        raise ValueError("alarm threshold must be finite and nonnegative")
    if not np.isfinite(gate_gain) or gate_gain < 0:
        raise ValueError("gate gain must be finite and nonnegative")
    sid, env_params = scenario_parameters(cfg)
    rho, nu = env_params["rho"], env_params["nu"]
    goals, obs, _, ua, uo = world
    E, Tn = cfg.episodes, cfg.horizon
    if goals.shape != (E, Tn + 1) or obs.shape != (E, Tn + 1):
        raise ValueError("invalid world tensor shape")
    if ua.shape != (E, Tn) or uo.shape != (E, Tn):
        raise ValueError("invalid random-number tensor shape")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("feedback q vector must contain four probabilities")
    if not 0.0 < rho <= 1.0 or not 0.0 <= nu <= 1.0:
        raise ValueError("invalid oracle environment parameters")

    rows = np.arange(E)
    mapping_transition = np.full((4, 4), r14.HAZARD / 3.0, dtype=np.float64)
    np.fill_diagonal(mapping_transition, 1.0 - r14.HAZARD)
    goal_transition = np.full((4, 4), nu / 4.0, dtype=np.float64)
    goal_transition[np.arange(4), np.arange(4)] += 1.0 - nu
    offsets = np.arange(4, dtype=np.int64)
    goals_index = np.arange(4, dtype=np.int64)
    expected_cue = (offsets[:, None] + goals_index[None, :]) % 4

    memory = np.zeros((E, 4, 4), dtype=np.float64)
    null_goal = np.full((E, 4), 0.25, dtype=np.float64)
    alt_joint = np.zeros((E, 4, 4), dtype=np.float64)
    alt_joint[:, 0, :] = 0.25
    cumulative_log_bf = np.zeros(E, dtype=np.float64)

    actions = np.empty((E, Tn), dtype=np.int8)
    passed_trace = np.empty((E, Tn), dtype=np.float32)
    correct_trace = np.empty((E, Tn), dtype=np.float32)
    eta_trace = np.empty((E, Tn), dtype=np.float32)
    signal_trace = np.empty((E, Tn), dtype=np.float32)
    increment_trace = np.empty((E, Tn), dtype=np.float32)
    cumulative_log_bf_trace = np.empty((E, Tn), dtype=np.float32)
    raw_alt_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    calibrated_alt_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    null_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    map1_posterior_trace = np.empty((E, Tn), dtype=np.float32)
    trigger_trace = np.empty((E, Tn), dtype=bool)
    alt_likelihood_trace = np.empty((E, Tn), dtype=np.float32)
    null_likelihood_trace = np.empty((E, Tn), dtype=np.float32)

    for t in range(Tn):
        cue = obs[:, t]
        action = r14.r8.comp.categorical_softmax(
            memory[rows, cue] / r14.TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        # Environment interface creates feedback from hidden goals. The detector
        # computations below receive only cue, selected action, and b.
        target_for_environment = goals[:, t]
        passed = ((action == target_for_environment) &
                  (uo[:, t] < rates[target_for_environment]))
        b = passed.astype(np.float64)

        if t == 0:
            null_prior = np.full((E, 4), 0.25, dtype=np.float64)
            alt_prior = np.zeros((E, 4, 4), dtype=np.float64)
            alt_prior[:, 0, :] = 0.25
        else:
            null_prior = null_goal @ goal_transition
            alt_prior = np.einsum("eij,ik,jl->ekl", alt_joint,
                                  mapping_transition, goal_transition)
        cue_like = np.where(cue[:, None, None] == expected_cue[None, :, :],
                            rho, (1.0 - rho) / 3.0)
        pass_if_goal = (action[:, None] == goals_index[None, :]) * rates[None, :]
        feedback_like = np.where(
            b[:, None] > 0.5, pass_if_goal,
            np.where(action[:, None] == goals_index[None, :],
                     1.0 - rates[None, :], 1.0))

        # Forecast pass probability conditional on observed cue/action, before b.
        alt_cue_joint = alt_prior * cue_like
        null_cue_joint = null_prior * cue_like[:, 0, :]
        alt_cue_norm = alt_cue_joint.sum(axis=(1, 2))
        null_cue_norm = null_cue_joint.sum(axis=1)
        if (np.any(~np.isfinite(alt_cue_norm)) or np.any(alt_cue_norm <= 0.0)
                or np.any(~np.isfinite(null_cue_norm)) or np.any(null_cue_norm <= 0.0)):
            raise FloatingPointError(f"invalid cue predictive normalization at t={t}")
        alt_forecast = (alt_cue_joint * pass_if_goal[:, None, :]).sum(axis=(1, 2)) / alt_cue_norm
        null_forecast = (null_cue_joint * pass_if_goal).sum(axis=1) / null_cue_norm
        alt_forecast = np.clip(alt_forecast, 1e-6, 1.0 - 1e-6)
        null_forecast = np.clip(null_forecast, 1e-6, 1.0 - 1e-6)

        # Conditional likelihoods for the observed cue-feedback pair.
        alt_unnorm = alt_prior * cue_like * feedback_like[:, None, :]
        null_unnorm = null_prior * cue_like[:, 0, :] * feedback_like
        L1 = alt_unnorm.sum(axis=(1, 2))
        L0 = null_unnorm.sum(axis=1)
        if (np.any(~np.isfinite(L1)) or np.any(L1 <= 0.0)
                or np.any(~np.isfinite(L0)) or np.any(L0 <= 0.0)):
            raise FloatingPointError(f"invalid HMM emission likelihood at t={t}")
        alt_joint = alt_unnorm / L1[:, None, None]
        null_goal = null_unnorm / L0[:, None]
        log_bf_increment = np.log(L1) - np.log(L0)
        cumulative_log_bf += log_bf_increment
        signal = np.maximum(cumulative_log_bf, 0.0)
        map1_posterior = alt_joint[:, 1:, :].sum(axis=(1, 2))

        # Platt is retained for forecast-quality reporting only. The structural
        # log Bayes factor uses the generative likelihoods L1/L0 unchanged.
        calibrated_forecast = (alt_forecast if calibrator is None else
                               r14.apply_calibrator(alt_forecast, calibrator))
        calibrated_forecast = np.clip(calibrated_forecast, 1e-6, 1.0 - 1e-6)

        eta = np.clip(r14.ETA0 + gate_gain * np.maximum(signal - alarm_threshold, 0.0),
                      0.02, 0.95)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target_for_environment).astype(np.float32)
        eta_trace[:, t] = eta
        signal_trace[:, t] = signal
        increment_trace[:, t] = log_bf_increment
        cumulative_log_bf_trace[:, t] = cumulative_log_bf
        raw_alt_forecast_trace[:, t] = alt_forecast
        calibrated_alt_forecast_trace[:, t] = calibrated_forecast
        null_forecast_trace[:, t] = null_forecast
        map1_posterior_trace[:, t] = map1_posterior
        trigger_trace[:, t] = signal > alarm_threshold
        alt_likelihood_trace[:, t] = L1
        null_likelihood_trace[:, t] = L0

    result = r14.summarize_cusum(
        actions, passed_trace, correct_trace, eta_trace, signal_trace,
        increment_trace, calibrated_alt_forecast_trace, null_forecast_trace,
        trigger_trace, raw_alt_forecast_trace)
    # Preserve explicit diagnostics for an auditable per-episode/per-step trace.
    result["map1_posterior_trace"] = map1_posterior_trace[None, ...]
    result["alt_likelihood_trace"] = alt_likelihood_trace[None, ...]
    result["null_likelihood_trace"] = null_likelihood_trace[None, ...]
    result["cumulative_log_bf_trace"] = cumulative_log_bf_trace[None, ...]
    stage = STAGE_BY_SEED[int(cfg.seed)]
    if stage in ("dev", "evaluation"):
        for t in range(Tn):
            HMM_STEP_DIAGNOSTICS.append({
                "stage": stage, "scenario": sid, "t": t,
                "episodes": E,
                "mean_pass": float(passed_trace[:, t].mean()),
                "mean_action_accuracy": float(correct_trace[:, t].mean()),
                "mean_eta": float(eta_trace[:, t].mean()),
                "mean_step_log_bf": float(increment_trace[:, t].mean()),
                "mean_cumulative_log_bf": float(cumulative_log_bf_trace[:, t].mean()),
                "mean_clipped_alarm_score": float(signal_trace[:, t].mean()),
                "mean_alt_raw_forecast": float(raw_alt_forecast_trace[:, t].mean()),
                "mean_alt_calibrated_forecast": float(calibrated_alt_forecast_trace[:, t].mean()),
                "mean_null_forecast": float(null_forecast_trace[:, t].mean()),
                "mean_posterior_nonzero_mapping": float(map1_posterior_trace[:, t].mean()),
                "mean_log_alt_likelihood": float(np.log(alt_likelihood_trace[:, t]).mean()),
                "mean_log_null_likelihood": float(np.log(null_likelihood_trace[:, t]).mean()),
                "trigger_fraction": float(trigger_trace[:, t].mean()),
                "threshold": float(alarm_threshold),
            })
    return result


def run_branch(out: Path, args, branch: str) -> None:
    old_argv, old_seeds, old_runner = sys.argv, r14.STAGE_SEEDS, r14.run_page_bf_cusum
    old_r16_seeds, old_r16_by_seed, old_r16_calls = r16.STAGE_SEEDS, r16.STAGE_BY_SEED, r16.CAPTURE_CALLS
    old_r16_declines = r16.DECLINES
    old_r16_step_diagnostics = r16.STEP_DIAGNOSTICS
    old_r16_episode_diagnostics = r16.EPISODE_DIAGNOSTICS
    r14.STAGE_SEEDS = STAGE_SEEDS.copy()
    if branch == "structured_hmm":
        r14.run_page_bf_cusum = run_structured_hmm
    elif branch in ("multi_delta", "fixed_delta_0_40"):
        r16.STAGE_SEEDS = STAGE_SEEDS.copy()
        r16.STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
        r16.CAPTURE_CALLS = {k: 0 for k in ("rate_calibration", "dev", "evaluation")}
        r16.STEP_DIAGNOSTICS = []
        r16.EPISODE_DIAGNOSTICS = []
        r16.DECLINES = (np.array([0.05, 0.10, 0.20, 0.40], dtype=np.float64)
                        if branch == "multi_delta" else
                        np.array([0.40], dtype=np.float64))
        r14.run_page_bf_cusum = r16.run_generalized_cusum
    else:
        raise ValueError(branch)
    if branch == "structured_hmm":
        HMM_STEP_DIAGNOSTICS.clear()
        for k in CALL_COUNTS:
            CALL_COUNTS[k] = 0
    sys.argv = [
        "round14_calibrated_predictive_cusum.py", "--out", str(out),
        "--forecast-calibration-episodes", str(args.forecast_calibration_episodes),
        "--threshold-calibration-episodes", str(args.threshold_calibration_episodes),
        "--rate-calibration-episodes", str(args.rate_calibration_episodes),
        "--dev-episodes", str(args.dev_episodes),
        "--evaluation-episodes", str(args.evaluation_episodes),
        "--bootstrap", str(args.bootstrap),
    ]
    try:
        r14.main()
        if branch == "structured_hmm":
            expected = {
                "forecast_calibration": len(STABLE_SCENARIO_ORDER),
                "threshold_calibration": len(STABLE_SCENARIO_ORDER),
                "rate_calibration": len(ALL_SCENARIO_ORDER),
                "dev": len(ALL_SCENARIO_ORDER),
                "evaluation": len(ALL_SCENARIO_ORDER),
            }
            if CALL_COUNTS != expected:
                raise RuntimeError(f"HMM scenario schedule mismatch: {CALL_COUNTS} != {expected}")
            write_csv(out / "hmm_step_diagnostics.csv", HMM_STEP_DIAGNOSTICS)
            for stage in ("dev", "evaluation"):
                relabel_hmm_step_metrics(out / f"{stage}_step_metrics.csv")
        else:
            write_round16_branch_diagnostics(out)
    finally:
        sys.argv = old_argv
        r14.STAGE_SEEDS = old_seeds
        r14.run_page_bf_cusum = old_runner
        r16.STAGE_SEEDS, r16.STAGE_BY_SEED, r16.CAPTURE_CALLS = (
            old_r16_seeds, old_r16_by_seed, old_r16_calls)
        r16.DECLINES = old_r16_declines
        r16.STEP_DIAGNOSTICS = old_r16_step_diagnostics
        r16.EPISODE_DIAGNOSTICS = old_r16_episode_diagnostics


def annotate_branch(out: Path, branch: str) -> None:
    meta_path = out / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["round"] = 17
    meta["title"] = {
        "structured_hmm": "Oracle-parameter structural mapping HMM Bayes-factor diagnostic",
        "multi_delta": "Round-16 generalized CUSUM contemporaneous baseline",
        "fixed_delta_0_40": "Fixed d=0.40 Page-CUSUM contemporaneous baseline",
    }[branch]
    meta["round17_branch"] = branch
    meta["round17_parameter_access"] = (
        "DIAGNOSTIC ORACLE: detector uses exact simulator rho, target transition noise nu, and q_z; it does not read hidden goals, drift labels, or switch time."
        if branch == "structured_hmm" else
        "No structural HMM parameter oracle; uses the frozen Round-16/15 predictive detector.")
    meta["round17_detection_family"] = {
        "structured_hmm": {
            "family": "static-map null versus hazard-switching map HMM",
            "mapping_hazard": r14.HAZARD,
            "score": "max(0, cumulative sum of log L1_t/L0_t)",
            "forecast": "alternative-model raw and stable-only Platt-calibrated forecasts saved separately",
        },
        "multi_delta": {
            "family": "finite-grid generalized Page CUSUM",
            "declines": [0.05, 0.10, 0.20, 0.40],
            "score": "maximum of four separate Page-CUSUM tracks",
        },
        "fixed_delta_0_40": {
            "family": "single-alternative Page CUSUM",
            "declines": [0.40],
            "score": "single Page-CUSUM track",
        },
    }[branch]
    meta["one_changed_submodule"] = {
        "structured_hmm": "Observation evidence model: latent goal/cue-map/feedback HMM replaces Bernoulli success-rate decline evidence.",
        "multi_delta": "Contemporaneous Round-16 reference: finite decline grid with max over four Page-CUSUM tracks.",
        "fixed_delta_0_40": "Contemporaneous ablation: one Page-CUSUM track with fixed probability decline d=0.40.",
    }[branch]
    meta["round17_stage_base_seeds"] = STAGE_SEEDS
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    selected_path = out / "selected_parameters.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    selected["round17_branch"] = branch
    selected["round17_parameter_access"] = meta["round17_parameter_access"]
    selected["round17_detection_family"] = meta["round17_detection_family"]
    selected["round17_stage_base_seeds"] = STAGE_SEEDS
    selected_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_common_worlds(branch_outs: list[Path]) -> None:
    """Fail if contemporaneous branches were not generated from identical worlds."""
    reference = None
    reference_path = None
    for branch_out in branch_outs:
        meta_path = branch_out / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        worlds = meta.get("world_seeds")
        if not isinstance(worlds, dict):
            raise ValueError(f"missing world_seeds in {meta_path}")
        if reference is None:
            reference, reference_path = worlds, meta_path
        elif worlds != reference:
            raise ValueError(f"branch worlds differ: {reference_path} vs {meta_path}")


def candidate_episode_rows(out: Path, stage: str) -> dict:
    with (out / f"{stage}_episode_metrics.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["scenario"], int(r["episode_id"])): r for r in rows
            if r["method"] == "page_predictive_cusum"}


def compare_pair(left_out: Path, right_out: Path, dest: Path,
                 left_name: str, right_name: str, stage: str, bootstrap: int) -> None:
    left = candidate_episode_rows(left_out, stage)
    right = candidate_episode_rows(right_out, stage)
    if left.keys() != right.keys():
        raise ValueError(f"episode keys differ for {left_name} vs {right_name}, stage={stage}")
    for key in left:
        left_seed = left[key].get("world_seed")
        right_seed = right[key].get("world_seed")
        if left_seed is not None and right_seed is not None and left_seed != right_seed:
            raise ValueError(f"world seed differs for {left_name} vs {right_name}: {key}")
    rows = []
    for mi, metric in enumerate(METRICS):
        by_scene = {}
        for sid in sorted({key[0] for key in left}):
            keys = sorted(key for key in left if key[0] == sid)
            diff = np.array([float(left[k][metric]) - float(right[k][metric]) for k in keys])
            if not np.isfinite(diff).all():
                raise ValueError(f"nonfinite comparison {stage}/{sid}/{metric}")
            by_scene[sid] = diff
            mean, lo, hi = r8.paired_ci(
                diff, STAGE_SEEDS[stage] + 1000 * mi + len(rows), bootstrap)
            rows.append({"stage": stage, "comparison": left_name + "_minus_" + right_name,
                         "scenario": sid, "metric": metric, "difference": mean,
                         "ci95_low": lo, "ci95_high": hi, "episodes": len(diff),
                         "independent_unit": "paired episode"})
        mean, lo, hi = r8.macro_ci(by_scene, STAGE_SEEDS[stage] + 500000 + 1000 * mi, bootstrap)
        rows.append({"stage": stage, "comparison": left_name + "_minus_" + right_name,
                     "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                     "difference": mean, "ci95_low": lo, "ci95_high": hi,
                     "episodes": min(len(v) for v in by_scene.values()),
                     "independent_unit": "paired episode within four fixed base worlds"})
    write_csv(dest, rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--forecast-calibration-episodes", type=int, default=512)
    ap.add_argument("--threshold-calibration-episodes", type=int, default=512)
    ap.add_argument("--rate-calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="add a fixed offset to every stage seed (use a disjoint offset for smoke runs)")
    args = ap.parse_args()
    if min(args.forecast_calibration_episodes, args.threshold_calibration_episodes,
           args.rate_calibration_episodes, args.dev_episodes, args.evaluation_episodes) < 2:
        raise ValueError("each stage requires at least two episodes")
    if args.bootstrap < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    if args.seed_offset:
        global STAGE_SEEDS, STAGE_BY_SEED
        STAGE_SEEDS = {k: int(v + args.seed_offset) for k, v in STAGE_SEEDS.items()}
        STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=False)
    design = ROOT / "ROUND17_STRUCTURED_MAPPING_HMM_DESIGN.md"
    (args.out / "round17_design_snapshot.md").write_text(design.read_text(encoding="utf-8"),
                                                         encoding="utf-8")
    branches = ("structured_hmm", "multi_delta", "fixed_delta_0_40")
    for branch in branches:
        out = args.out / branch
        r14.r1.write_json(args.out / "status.json",
                          {"state": "running", "branch": branch})
        print(f"ROUND17 START {branch}", flush=True)
        run_branch(out, args, branch)
        annotate_branch(out, branch)
        print(f"ROUND17 COMPLETE {branch}", flush=True)

    branch_outs = [args.out / branch for branch in branches]
    validate_common_worlds(branch_outs)

    for stage in ("dev", "evaluation"):
        compare_pair(branch_outs[0], branch_outs[1],
                     args.out / f"hmm_minus_multi_delta_{stage}.csv",
                     "structured_hmm_oracle", "multi_delta", stage, args.bootstrap)
        compare_pair(branch_outs[0], branch_outs[2],
                     args.out / f"hmm_minus_fixed_delta_{stage}.csv",
                     "structured_hmm_oracle", "fixed_delta_0_40", stage, args.bootstrap)

    r14.r1.write_json(args.out / "metadata.json", {
        "round": 17,
        "title": "Diagnostic upper-bound test of a structural latent-mapping HMM detector",
        "one_changed_submodule": "Evidence likelihood: latent goal/cue mapping/feedback HMM Bayes factor replaces Bernoulli decline evidence.",
        "parameter_access": "ORACLE diagnostic: exact simulator cue reliability rho, goal transition noise nu, and feedback q_z; no hidden goals, drift label, or switch-time access.",
        "branches": list(branches),
        "counts_per_condition": {
            "forecast_calibration": args.forecast_calibration_episodes,
            "threshold_calibration": args.threshold_calibration_episodes,
            "rate_calibration": args.rate_calibration_episodes,
            "dev": args.dev_episodes, "evaluation": args.evaluation_episodes},
        "bootstrap_reps": args.bootstrap, "stage_base_seeds": STAGE_SEEDS,
        "runner_sha256": sha256_file(Path(__file__)),
        "design_sha256": sha256_file(design),
        "round14_sha256": sha256_file(Path(r14.__file__)),
        "round16_sha256": sha256_file(Path(r16.__file__)),
        "comparison_files": ["hmm_minus_multi_delta_evaluation.csv",
                             "hmm_minus_fixed_delta_evaluation.csv"],
        "statistics": "Episode-level paired bootstrap; macro over eight fixed conditions with joint mode resampling within four fixed worlds.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    r14.r1.write_json(args.out / "status.json",
                      {"state": "complete", "branches": list(branches),
                       "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out),
                      "branches": list(branches)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

