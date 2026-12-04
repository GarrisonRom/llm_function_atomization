#!/usr/bin/env python3
"""Round 11: calibrate BOCPD alarms to an episode-level false-alarm target."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import iterative_tune_round1 as r1
import round8_gated_memory as r8
import round10_bocpd_gate as r10
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "run_20261129_round10_bocpd"
STAGE_SEEDS = {
    "threshold_calibration": 2026112921,
    "rate_calibration": 2026112922,
    "dev": 2026112923,
    "evaluation": 2026112924,
}
WINDOWS = r8.WINDOWS
HAZARD = 0.01  # frozen from Round 10 pilot
TARGET_FWER = 0.05
ETA0 = 0.5
GATE_GAIN = 0.45
TEMPERATURE = 0.003125


def safe_mean(values) -> float:
    x = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else math.nan


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def attach_common_trigger_diagnostics(result: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add method-specific gate-trigger summaries with a common schema."""
    trace = np.asarray(result["trigger_trace"], dtype=bool)
    if trace.ndim != 3:
        raise ValueError("trigger_trace must have shape [method, episode, time]")
    horizon = trace.shape[2]
    split = min(60, horizon)
    result["any_trigger"] = trace.any(axis=2)
    result["any_pre_trigger"] = trace[:, :, :split].any(axis=2)
    result["any_second_half_trigger"] = trace[:, :, split:].any(axis=2)
    result["pre_trigger_fraction"] = trace[:, :, :split].mean(axis=2)
    result["second_half_trigger_fraction"] = trace[:, :, split:].mean(axis=2)
    result["conditional_second_half_detection"] = np.full(
        result["any_trigger"].shape, np.nan, dtype=np.float64
    )
    result["first_second_half_trigger"] = np.full(
        result["any_trigger"].shape, np.nan, dtype=np.float64
    )
    for j in range(trace.shape[0]):
        for i in range(trace.shape[1]):
            pre = result["any_pre_trigger"][j, i]
            post_idx = np.flatnonzero(trace[j, i, split:])
            if post_idx.size:
                result["first_second_half_trigger"][j, i] = float(post_idx[0])
                if not pre:
                    result["conditional_second_half_detection"][j, i] = 1.0
            elif not pre:
                result["conditional_second_half_detection"][j, i] = 0.0
    if "cp_trace" in result:
        cp = np.asarray(result["cp_trace"], dtype=np.float64)
        result["max_cp"] = cp.max(axis=2)
        result["mean_cp"] = cp.mean(axis=2)
    else:
        shape = result["any_trigger"].shape
        result["max_cp"] = np.full(shape, np.nan)
        result["mean_cp"] = np.full(shape, np.nan)
    return result


def run_calibrated_bocpd(cfg: sim.Config, world: tuple, rates: np.ndarray,
                         alarm_threshold: float, gate_gain: float = GATE_GAIN) -> dict[str, np.ndarray]:
    """Beta-Bernoulli BOCPD; only the alarm cutoff/gate amplitude are explicit inputs.

    State tensors are [episode, cue=4, action=4, run_length=horizon+1].
    A cue-action posterior advances only when that cell is selected.
    """
    if not np.isfinite(alarm_threshold) or not 0.0 <= alarm_threshold <= 1.0:
        raise ValueError("alarm_threshold must be a finite probability")
    if not np.isfinite(gate_gain) or gate_gain < 0:
        raise ValueError("gate_gain must be nonnegative and finite")
    goals, obs, _, ua, uo = world
    episodes, horizon = cfg.episodes, cfg.horizon
    if goals.shape != (episodes, horizon + 1) or obs.shape != (episodes, horizon + 1):
        raise ValueError("invalid world tensor shape")
    if ua.shape != (episodes, horizon) or uo.shape != (episodes, horizon):
        raise ValueError("invalid random-number tensor shape")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must contain four probabilities")

    rows = np.arange(episodes)
    memory = np.zeros((episodes, 4, 4), dtype=np.float64)
    run_prob = np.zeros((episodes, 4, 4, horizon + 1), dtype=np.float64)
    run_prob[..., 0] = 1.0
    alpha = np.ones_like(run_prob)
    beta = np.ones_like(run_prob)

    actions = np.empty((episodes, horizon), dtype=np.int8)
    passed_trace = np.empty((episodes, horizon), dtype=np.float32)
    correct_trace = np.empty((episodes, horizon), dtype=np.float32)
    eta_trace = np.empty((episodes, horizon), dtype=np.float32)
    cp_trace = np.empty((episodes, horizon), dtype=np.float32)
    pred_trace = np.empty((episodes, horizon), dtype=np.float32)
    trigger_trace = np.empty((episodes, horizon), dtype=bool)

    for t in range(horizon):
        cue = obs[:, t]
        target = goals[:, t]
        action = r8.comp.categorical_softmax(memory[rows, cue] / TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        passed = (action == target) & (uo[:, t] < rates[target])
        b = passed.astype(np.float64)

        old_prob = run_prob[rows, cue, action, :].copy()
        old_alpha = alpha[rows, cue, action, :].copy()
        old_beta = beta[rows, cue, action, :].copy()
        q_run = old_alpha / (old_alpha + old_beta)
        pred = HAZARD * 0.5 + (1.0 - HAZARD) * np.sum(old_prob * q_run, axis=1)
        pred = np.clip(pred, 0.0, 1.0)

        likelihood = np.where(b[:, None] > 0.5, q_run, 1.0 - q_run)
        unnorm0 = HAZARD * 0.5 * old_prob.sum(axis=1)
        # A run at maximum horizon cannot grow; shift only bins 0..horizon-1.
        growth = (1.0 - HAZARD) * old_prob[:, :-1] * likelihood[:, :-1]
        normalizer = unnorm0 + growth.sum(axis=1)
        if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0.0):
            raise FloatingPointError(f"invalid BOCPD normalization at global t={t}")
        cp_prob = unnorm0 / normalizer

        new_prob = np.zeros_like(old_prob)
        new_prob[:, 0] = cp_prob
        new_prob[:, 1:] = growth / normalizer[:, None]
        new_alpha = np.empty_like(old_alpha)
        new_beta = np.empty_like(old_beta)
        new_alpha[:, 0] = 1.0 + b
        new_beta[:, 0] = 1.0 + (1.0 - b)
        new_alpha[:, 1:] = old_alpha[:, :-1] + b[:, None]
        new_beta[:, 1:] = old_beta[:, :-1] + (1.0 - b[:, None])

        triggered = cp_prob > alarm_threshold
        eta = np.clip(ETA0 + gate_gain * np.maximum(cp_prob - alarm_threshold, 0.0),
                      0.02, 0.95)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)
        run_prob[rows, cue, action, :] = new_prob
        alpha[rows, cue, action, :] = new_alpha
        beta[rows, cue, action, :] = new_beta

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta
        cp_trace[:, t] = cp_prob
        pred_trace[:, t] = pred
        trigger_trace[:, t] = triggered

    b = passed_trace.astype(np.float64)
    out = {
        "actions": actions[None, ...],
        "passed": passed_trace[None, ...],
        "correct": correct_trace[None, ...],
        "passed_trace": passed_trace[None, ...],
        "correct_trace": correct_trace[None, ...],
        "eta_trace": eta_trace[None, ...],
        "cp_trace": cp_trace[None, ...],
        "pred_trace": pred_trace[None, ...],
        "trigger_trace": trigger_trace[None, ...],
        "brier": ((b - pred_trace) ** 2).mean(axis=1, keepdims=True).T,
        "prediction_bias": (pred_trace.astype(np.float64) - b).mean(axis=1, keepdims=True).T,
        "mean_eta": eta_trace.mean(axis=1, keepdims=True).T,
        "mean_cp": cp_trace.mean(axis=1, keepdims=True).T,
        "trigger_fraction": trigger_trace.mean(axis=1, keepdims=True).T,
        "pre_trigger_fraction": trigger_trace[:, :min(60, horizon)].mean(axis=1, keepdims=True).T,
        "second_half_trigger_fraction": trigger_trace[:, min(60, horizon):].mean(axis=1, keepdims=True).T,
        "any_trigger": trigger_trace.any(axis=1, keepdims=True).T,
        "any_pre_trigger": trigger_trace[:, :min(60, horizon)].any(axis=1, keepdims=True).T,
        "any_second_half_trigger": trigger_trace[:, min(60, horizon):].any(axis=1, keepdims=True).T,
        "conditional_second_half_detection": np.full((1, episodes), np.nan),
        "first_second_half_trigger": np.full((1, episodes), np.nan),
        "max_cp": cp_trace.max(axis=1, keepdims=True).T,
    }
    for i in range(episodes):
        pre_any = trigger_trace[i, :min(60, horizon)].any()
        post = np.flatnonzero(trigger_trace[i, min(60, horizon):])
        if post.size:
            out["first_second_half_trigger"][0, i] = float(post[0])
            if not pre_any:
                out["conditional_second_half_detection"][0, i] = 1.0
        elif not pre_any:
            out["conditional_second_half_detection"][0, i] = 0.0
    for label, (start, end) in WINDOWS.items():
        lo, hi = min(start, horizon), min(end, horizon)
        if hi <= lo:
            out[f"{label}_pass"] = np.full((1, episodes), np.nan)
            out[f"{label}_accuracy"] = np.full((1, episodes), np.nan)
        else:
            out[f"{label}_pass"] = passed_trace[None, :, lo:hi].mean(axis=2)
            out[f"{label}_accuracy"] = correct_trace[None, :, lo:hi].mean(axis=2)
    return out


def scenario_world(stage_seed: int, counts: int) -> tuple[dict, dict]:
    scenarios = r10.scenario_map()
    cfgs = {}
    seeds = {}
    for sid in scenarios:
        base = sid.split("__", 1)[0]
        seeds[sid] = r1.world_seed(stage_seed, base)
    return scenarios, seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_20261129_round11_false_alarm")
    parser.add_argument("--calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.calibration_episodes, args.dev_episodes, args.evaluation_episodes) < 2:
        raise ValueError("each episode count must be at least 2")
    if args.bootstrap < 100:
        raise ValueError("bootstrap count must be at least 100")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite: {args.out}")

    source_status = json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if source_status.get("state") != "complete" or source_meta.get("round") != 10:
        raise ValueError("Round 10 source must be complete")
    old_selected = source_meta["selected"]
    if float(old_selected["hazard"]) != HAZARD:
        raise ValueError("frozen Round-10 hazard is not the expected 0.01")
    historical = sim.load_historical_proxy()
    r8_meta = json.loads((ROOT / "run_20261127_round8" / "metadata.json").read_text(encoding="utf-8"))
    for path in (Path(r8.__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.comp.__file__)):
        if r1.file_hash(path) != r8_meta["code_sha256"].get(path.name):
            raise ValueError(f"frozen Round-8 dependency changed: {path.name}")
    for path in (Path(r10.__file__),):
        if r1.file_hash(path) != source_meta["code_sha256"].get(path.name):
            raise ValueError(f"Round-10 source changed after completion: {path.name}")

    scenarios = r10.scenario_map()
    proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS], dtype=np.float64)
    counts = {
        "threshold_calibration": args.calibration_episodes,
        "rate_calibration": args.calibration_episodes,
        "dev": args.dev_episodes,
        "evaluation": args.evaluation_episodes,
    }
    seeds = {
        stage: {sid: r1.world_seed(base_seed, sid.split("__", 1)[0])
                for sid in scenarios}
        for stage, base_seed in STAGE_SEEDS.items()
    }
    seed_sets = [set(v.values()) for v in seeds.values()]
    if any(a & b for i, a in enumerate(seed_sets) for b in seed_sets[i + 1:]):
        raise ValueError("stage seed sets overlap")
    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "threshold_calibration"})

    # Threshold calibration uses only stationary worlds and a fixed-rate monitor
    # policy (gate_gain=0), so the alarm cutoff is not fitted to a gated trajectory.
    stationary_ids = [sid for sid, sc in scenarios.items()
                      if not sc["drift"]]
    null_maxima = []
    threshold_rows = []
    threshold_summary = []
    for sid in stationary_ids:
        sc = scenarios[sid]
        cfg = sim.Config(episodes=counts["threshold_calibration"], horizon=120,
                         seed=STAGE_SEEDS["threshold_calibration"], bootstrap=args.bootstrap)
        world = r1.make_data(cfg, sc, seeds["threshold_calibration"][sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        monitor = run_calibrated_bocpd(cfg, world, rates, alarm_threshold=1.0, gate_gain=0.0)
        vals = monitor["max_cp"][0]
        null_maxima.extend(vals.tolist())
        for ep, value in enumerate(vals):
            threshold_rows.append({
                "scenario": sid, "episode_id": ep, "world_seed": seeds["threshold_calibration"][sid],
                "episode_max_posterior_cp": float(value),
            })
        print(f"threshold calibration {sid}", flush=True)
    threshold = float(np.quantile(np.asarray(null_maxima, dtype=np.float64),
                                  1.0 - TARGET_FWER, method="higher"))
    for sid in stationary_ids:
        values = np.asarray([x["episode_max_posterior_cp"] for x in threshold_rows
                             if x["scenario"] == sid], dtype=np.float64)
        threshold_summary.append({
            "scenario": sid, "episodes": int(values.size),
            "mean_episode_max": float(values.mean()),
            "q95_episode_max_pooled_threshold": threshold,
            "empirical_fwer_at_pooled_threshold": float((values > threshold).mean()),
            "target_fwer": TARGET_FWER,
        })
    write_csv(args.out / "threshold_calibration_episodes.csv", threshold_rows)
    write_csv(args.out / "threshold_calibration_summary.csv", threshold_summary)
    r1.write_json(args.out / "selected_parameters.json", {
        "hazard": HAZARD, "target_episode_fwer": TARGET_FWER,
        "alarm_threshold": threshold, "eta0": ETA0, "gate_gain": GATE_GAIN,
        "temperature": TEMPERATURE,
    })

    # Mean-rate matching uses a separate calibration seed and all eight worlds.
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "rate_calibration"})
    eta_condition_means = []
    rate_rows = []
    rate_episode_rows = []
    for sid, sc in scenarios.items():
        cfg = sim.Config(episodes=counts["rate_calibration"], horizon=120,
                         seed=STAGE_SEEDS["rate_calibration"], bootstrap=args.bootstrap)
        world = r1.make_data(cfg, sc, seeds["rate_calibration"][sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = run_calibrated_bocpd(cfg, world, rates, alarm_threshold=threshold)
        eta_mean = safe_mean(result["mean_eta"][0])
        eta_condition_means.append(eta_mean)
        rate_rows.append({
            "scenario": sid, "episodes": cfg.episodes, "world_seed": seeds["rate_calibration"][sid],
            "mean_eta": eta_mean, "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
            "episode_any_trigger": safe_mean(result["any_trigger"][0]),
            "mean_cp_probability": safe_mean(result["mean_cp"][0]),
        })
        for ep in range(cfg.episodes):
            rate_episode_rows.append({
                "scenario": sid, "episode_id": ep, "world_seed": seeds["rate_calibration"][sid],
                "mean_eta": float(result["mean_eta"][0, ep]),
                "trigger_fraction": float(result["trigger_fraction"][0, ep]),
                "episode_any_trigger": bool(result["any_trigger"][0, ep]),
            })
        print(f"rate calibration {sid}", flush=True)
    matched_eta = float(np.mean(eta_condition_means))
    write_csv(args.out / "rate_calibration_conditions.csv", rate_rows)
    write_csv(args.out / "rate_calibration_episodes.csv", rate_episode_rows)
    fixed_config = {"eta": matched_eta, "temperature": TEMPERATURE}
    anchor_config = {"eta0": 0.5, "kappa": 0.5, "tau": 0.1,
                     "temperature": TEMPERATURE}

    pair_metrics = ("all_pass", "all_accuracy", "immediate_pass", "post_early_pass",
                    "post_late_pass", "brier")
    for stage in ("dev", "evaluation"):
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        cfg = sim.Config(episodes=counts[stage], horizon=120, seed=STAGE_SEEDS[stage],
                         bootstrap=args.bootstrap)
        metrics_rows = []
        pairs_rows = []
        macro_rows = []
        episode_rows = []
        step_rows = []
        pair_diffs = {metric: {} for metric in pair_metrics}
        for sid, sc in scenarios.items():
            world = r1.make_data(cfg, sc, seeds[stage][sid])
            rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            candidate = attach_common_trigger_diagnostics(
                run_calibrated_bocpd(cfg, world, rates, alarm_threshold=threshold)
            )
            anchor = attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "anchor", anchor_config, world, rates)
            )
            fixed = attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "fixed", fixed_config, world, rates)
            )
            for method, result in (("bocpd_fwer", candidate), ("r8_anchor", anchor),
                                   ("matched_fixed", fixed)):
                row = {
                    "scenario": sid, "method": method, "episodes": cfg.episodes,
                    "world_seed": seeds[stage][sid],
                    "all_pass": safe_mean(result["all_pass"][0]),
                    "all_accuracy": safe_mean(result["all_accuracy"][0]),
                    "mean_eta": safe_mean(result["mean_eta"][0]),
                    "brier": safe_mean(result["brier"][0]),
                    "mean_prediction": safe_mean(result["pred_trace"][0]),
                    "observed_pass_rate": safe_mean(result["passed_trace"][0]),
                    "prediction_bias": safe_mean(result["prediction_bias"][0]),
                    "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
                    "episode_any_trigger": safe_mean(result["any_trigger"][0]),
                    "pre_trigger_fraction": safe_mean(result["pre_trigger_fraction"][0]),
                    "second_half_trigger_fraction": safe_mean(result["second_half_trigger_fraction"][0]),
                    "second_half_detection_given_no_pre": safe_mean(
                        result["conditional_second_half_detection"][0]
                    ),
                    "first_second_half_trigger": safe_mean(
                        result["first_second_half_trigger"][0]
                    ),
                    "mean_cp_probability": safe_mean(result["mean_cp"][0]),
                    "episode_max_cp": safe_mean(result["max_cp"][0]),
                }
                metrics_rows.append(row)
                for ep in range(cfg.episodes):
                    episode_rows.append({
                        "scenario": sid, "method": method, "episode_id": ep,
                        "world_seed": seeds[stage][sid],
                        "all_pass": float(result["all_pass"][0, ep]),
                        "all_accuracy": float(result["all_accuracy"][0, ep]),
                        "immediate_pass": float(result["immediate_pass"][0, ep]),
                        "post_early_pass": float(result["post_early_pass"][0, ep]),
                        "post_late_pass": float(result["post_late_pass"][0, ep]),
                        "brier": float(result["brier"][0, ep]),
                        "prediction_bias": float(result["prediction_bias"][0, ep]),
                        "mean_eta": float(result["mean_eta"][0, ep]),
                        "trigger_fraction": float(result["trigger_fraction"][0, ep]),
                        "episode_any_trigger": bool(result["any_trigger"][0, ep]),
                        "pre_trigger_fraction": float(result["pre_trigger_fraction"][0, ep]),
                        "second_half_trigger_fraction": float(
                            result["second_half_trigger_fraction"][0, ep]
                        ),
                        "second_half_detection_given_no_pre": float(
                            result["conditional_second_half_detection"][0, ep]
                        ),
                        "first_second_half_trigger": float(
                            result["first_second_half_trigger"][0, ep]
                        ),
                        "episode_max_cp": float(result["max_cp"][0, ep]),
                    })
                for t in range(cfg.horizon):
                    step_rows.append({
                        "scenario": sid, "method": method, "t": t,
                        "mean_pass": float(result["passed_trace"][0, :, t].mean()),
                        "mean_accuracy": float(result["correct_trace"][0, :, t].mean()),
                        "mean_eta": float(result["eta_trace"][0, :, t].mean()),
                        "mean_cp_probability": (
                            float(result["cp_trace"][0, :, t].mean())
                            if method == "bocpd_fwer" else math.nan
                        ),
                        "trigger_rate": float(result["trigger_trace"][0, :, t].mean()),
                        "mean_prediction": float(result["pred_trace"][0, :, t].mean()),
                        "episodes": cfg.episodes,
                    })

            for metric in pair_metrics:
                diff = candidate[metric][0] - fixed[metric][0]
                pair_diffs[metric][sid] = diff
                mean, lo, hi = r8.paired_ci(
                    diff, STAGE_SEEDS[stage] + len(pairs_rows) + 100, args.bootstrap
                )
                pairs_rows.append({
                    "candidate": "bocpd_fwer", "baseline": "matched_fixed", "scenario": sid,
                    "metric": metric, "difference": mean, "ci95_low": lo, "ci95_high": hi,
                    "episodes": cfg.episodes, "independent_unit": "paired episode",
                })
            diff = candidate["all_pass"][0] - anchor["all_pass"][0]
            mean, lo, hi = r8.paired_ci(diff, STAGE_SEEDS[stage] + 909, args.bootstrap)
            pairs_rows.append({
                "candidate": "bocpd_fwer", "baseline": "r8_anchor", "scenario": sid,
                "metric": "all_pass", "difference": mean, "ci95_low": lo, "ci95_high": hi,
                "episodes": cfg.episodes, "independent_unit": "paired episode",
            })
            print(f"{stage} {sid}", flush=True)

        for metric, by_scene in pair_diffs.items():
            mean, lo, hi = r8.macro_ci(
                by_scene, STAGE_SEEDS[stage] + 500000 + len(macro_rows), args.bootstrap
            )
            macro_rows.append({
                "candidate": "bocpd_fwer", "baseline": "matched_fixed",
                "metric": metric, "difference": mean, "ci95_low": lo, "ci95_high": hi,
                "base_scenarios": 4, "modes_per_base": 2,
                "episodes_per_condition": cfg.episodes,
                "bootstrap_reps": args.bootstrap,
                "independent_unit": "paired episode within each fixed base world",
            })
        write_csv(args.out / f"{stage}_metrics.csv", metrics_rows)
        write_csv(args.out / f"{stage}_pairs.csv", pairs_rows)
        write_csv(args.out / f"{stage}_macro_pairs.csv", macro_rows)
        write_csv(args.out / f"{stage}_episode_metrics.csv", episode_rows)
        write_csv(args.out / f"{stage}_step_metrics.csv", step_rows)

    metadata = {
        "round": 11,
        "title": "Episode-level false-alarm calibration of BOCPD alarm threshold",
        "research_question": "Does a BOCPD alarm cutoff calibrated to a 5% episode-level false-alarm target improve feedback-memory adaptation over a mean-rate-matched fixed update rate?",
        "one_changed_submodule": "Alarm threshold: Round 10 compared posterior cp probability gamma to prior hazard H; Round 11 calibrates tau from the null distribution of the episode maximum gamma. Hazard, likelihood, memory, eta0, gain and temperature remain frozen.",
        "equations": {
            "run_length_predictive": "q_r=alpha_r/(alpha_r+beta_r)",
            "predictive_feedback": "p_minus=H/2+(1-H)*sum_r R_r*q_r",
            "posterior_changepoint": "gamma=R_new[0]",
            "episode_statistic": "M_i=max_{t=0,...,119} gamma_{i,t}",
            "threshold": "tau=empirical_quantile_{0.95,higher}(M_i | stationary calibration episodes)",
            "gate": "eta=clip(0.5+0.45*max(gamma-tau,0),0.02,0.95)",
        },
        "false_alarm_definition": "A stationary episode has a false alarm if any global step has gamma>tau; this is episode-wise family-wise false alarm over 120 opportunities.",
        "threshold_calibration": {
            "target_fwer": TARGET_FWER,
            "quantile": "numpy.quantile(method='higher')",
            "stationary_conditions": stationary_ids,
            "policy": "monitor-only BOCPD with gate_gain=0, hence fixed eta=0.5 during threshold fitting",
            "episodes_per_condition": args.calibration_episodes,
            "threshold_seed": STAGE_SEEDS["threshold_calibration"],
        },
        "rate_calibration": {
            "episodes_per_condition": args.calibration_episodes,
            "seed": STAGE_SEEDS["rate_calibration"],
            "matching": "equal-weight average of eight condition-specific mean eta values",
        },
        "frozen": {
            "hazard": HAZARD, "eta0": ETA0, "gate_gain": GATE_GAIN,
            "temperature": TEMPERATURE, "beta_prior": [1.0, 1.0],
            "round8_anchor": anchor_config,
        },
        "selected": {"alarm_threshold": threshold, "matched_fixed_eta": matched_eta},
        "stage_episode_counts": counts,
        "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": seeds,
        "scenarios": scenarios,
        "historical_proxy": historical,
        "source_round10_metadata_sha256": r1.file_hash(SOURCE / "metadata.json"),
        "source_round8_metadata_sha256": r1.file_hash(ROOT / "run_20261127_round8" / "metadata.json"),
        "code_sha256": {
            p.name: r1.file_hash(p)
            for p in (Path(__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.__file__),
                      Path(r8.comp.__file__), Path(r10.__file__))
        },
        "statistics": {
            "main_unit": "episode",
            "bootstrap": args.bootstrap,
            "condition_macro": "equal average across eight fixed conditions",
            "ci": "paired percentile bootstrap; macro resamples paired episodes within each base world and averages the two feedback modes",
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
    }
    r1.write_json(args.out / "metadata.json", metadata)
    r1.write_json(args.out / "status.json", {
        "state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()
    })
    print(json.dumps({
        "state": "complete", "out": str(args.out),
        "selected": {"alarm_threshold": threshold, "matched_fixed_eta": matched_eta},
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
