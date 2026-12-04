#!/usr/bin/env python3
"""Round 13: Page CUSUM over prequential predictive likelihood ratios."""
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
import round11_false_alarm_gate as r11
import round12_global_bocpd as r12
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE_R12 = ROOT / "run_20261129_round12_global_bocpd"
STAGE_SEEDS = {
    "threshold_calibration": 2026112941,
    "rate_calibration": 2026112942,
    "dev": 2026112943,
    "evaluation": 2026112944,
}
HAZARD = 0.01
TARGET_FWER = 0.05
ETA0 = 0.5
GATE_GAIN = 0.45
TEMPERATURE = 0.003125
DELTA = 0.40
ALT_FLOOR = 0.05
WINDOWS = r8.WINDOWS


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


def run_page_bf_cusum(cfg: sim.Config, world: tuple, rates: np.ndarray,
                      alarm_threshold: float, gate_gain: float = GATE_GAIN) -> dict[str, np.ndarray]:
    """One global Page CUSUM of predictable Bernoulli log-likelihood ratios.

    State shapes:
      memory       [E,4,4]
      run posterior [E,T+1]
      beta counts   [E,T+1,4,4]
      CUSUM         [E]
    The current selected-cell continuation probability is previsible from prior
    BOCPD state. The alternative lowers it by DELTA, clipped away from 0/1.
    """
    if not np.isfinite(alarm_threshold) or not 0 <= alarm_threshold <= 100:
        raise ValueError("CUSUM threshold must be finite and nonnegative")
    if not np.isfinite(gate_gain) or gate_gain < 0:
        raise ValueError("gate gain must be nonnegative and finite")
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
    run_prob = np.zeros((episodes, horizon + 1), dtype=np.float64)
    run_prob[:, 0] = 1.0
    alpha = np.full((episodes, horizon + 1, 4, 4), 1.0, dtype=np.float32)
    beta = np.full_like(alpha, 1.0)
    cusum = np.zeros(episodes, dtype=np.float64)

    actions = np.empty((episodes, horizon), dtype=np.int8)
    passed_trace = np.empty((episodes, horizon), dtype=np.float32)
    correct_trace = np.empty((episodes, horizon), dtype=np.float32)
    eta_trace = np.empty((episodes, horizon), dtype=np.float32)
    signal_trace = np.empty((episodes, horizon), dtype=np.float32)
    increment_trace = np.empty((episodes, horizon), dtype=np.float32)
    p0_trace = np.empty((episodes, horizon), dtype=np.float32)
    p1_trace = np.empty((episodes, horizon), dtype=np.float32)
    trigger_trace = np.empty((episodes, horizon), dtype=bool)

    eps = 1e-6
    for t in range(horizon):
        cue = obs[:, t]
        target = goals[:, t]
        action = r8.comp.categorical_softmax(memory[rows, cue] / TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        passed = (action == target) & (uo[:, t] < rates[target])
        b = passed.astype(np.float64)

        old_prob = run_prob
        old_alpha = alpha[rows, :, cue, action].astype(np.float64)
        old_beta = beta[rows, :, cue, action].astype(np.float64)
        q_run = old_alpha / (old_alpha + old_beta)
        # Null forecast conditional on the current regime continuing; this is
        # previsible from history and does not include a new-segment hazard term.
        p0 = np.sum(old_prob * q_run, axis=1)
        p0 = np.clip(p0, eps, 1.0 - eps)
        p1 = np.clip(p0 - DELTA, ALT_FLOOR, 1.0 - ALT_FLOOR)
        ell = np.where(
            b > 0.5,
            np.log(p1 / p0),
            np.log((1.0 - p1) / (1.0 - p0)),
        )
        cusum = np.maximum(0.0, cusum + ell)
        signal = cusum.copy()
        trigger = signal > alarm_threshold

        likelihood = np.where(b[:, None] > 0.5, q_run, 1.0 - q_run)
        cp_unnorm = HAZARD * 0.5 * old_prob.sum(axis=1)
        growth = (1.0 - HAZARD) * old_prob[:, :-1] * likelihood[:, :-1]
        normalizer = cp_unnorm + growth.sum(axis=1)
        if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0.0):
            raise FloatingPointError(f"invalid BOCPD normalization at global t={t}")
        cp_prob = cp_unnorm / normalizer
        new_prob = np.zeros_like(old_prob)
        new_prob[:, 0] = cp_prob
        new_prob[:, 1:] = growth / normalizer[:, None]

        new_alpha = np.ones_like(alpha)
        new_beta = np.ones_like(beta)
        new_alpha[:, 0, cue, action] = 1.0 + b.astype(np.float32)
        new_beta[:, 0, cue, action] = 1.0 + (1.0 - b).astype(np.float32)
        ep_idx = rows[:, None]
        run_idx = np.arange(1, horizon + 1, dtype=np.int64)[None, :]
        new_alpha[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            alpha[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + b[:, None]
        )
        new_beta[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            beta[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + (1.0 - b[:, None])
        )

        eta = np.clip(ETA0 + gate_gain * np.maximum(signal - alarm_threshold, 0.0),
                      0.02, 0.95)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)
        run_prob = new_prob
        alpha = new_alpha
        beta = new_beta

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta
        signal_trace[:, t] = signal
        increment_trace[:, t] = ell
        p0_trace[:, t] = p0
        p1_trace[:, t] = p1
        trigger_trace[:, t] = trigger

    return summarize_cusum(actions, passed_trace, correct_trace, eta_trace,
                           signal_trace, increment_trace, p0_trace, p1_trace,
                           trigger_trace)


def summarize_cusum(actions, passed, correct, eta, signal, increment, p0, p1, trigger):
    episodes, horizon = passed.shape
    passed64 = passed.astype(np.float64)
    out = {
        "actions": actions[None, ...],
        "passed": passed[None, ...],
        "correct": correct[None, ...],
        "passed_trace": passed[None, ...],
        "correct_trace": correct[None, ...],
        "eta_trace": eta[None, ...],
        "signal_trace": signal[None, ...],
        "increment_trace": increment[None, ...],
        "p0_trace": p0[None, ...],
        "p1_trace": p1[None, ...],
        "trigger_trace": trigger[None, ...],
        "brier": ((passed64 - p0) ** 2).mean(axis=1, keepdims=True).T,
        "prediction_bias": (p0 - passed64).mean(axis=1, keepdims=True).T,
        "mean_eta": eta.mean(axis=1, keepdims=True).T,
        "mean_signal": signal.mean(axis=1, keepdims=True).T,
        "max_signal": signal.max(axis=1, keepdims=True).T,
        "trigger_fraction": trigger.mean(axis=1, keepdims=True).T,
        "pre_trigger_fraction": trigger[:, :min(60, horizon)].mean(axis=1, keepdims=True).T,
        "second_half_trigger_fraction": trigger[:, min(60, horizon):].mean(axis=1, keepdims=True).T,
        "any_trigger": trigger.any(axis=1, keepdims=True).T,
        "any_pre_trigger": trigger[:, :min(60, horizon)].any(axis=1, keepdims=True).T,
        "any_second_half_trigger": trigger[:, min(60, horizon):].any(axis=1, keepdims=True).T,
        "conditional_second_half_detection": np.full((1, episodes), np.nan),
        "first_second_half_trigger": np.full((1, episodes), np.nan),
    }
    for i in range(episodes):
        pre = trigger[i, :min(60, horizon)].any()
        post = np.flatnonzero(trigger[i, min(60, horizon):])
        if post.size:
            out["first_second_half_trigger"][0, i] = float(post[0])
            if not pre:
                out["conditional_second_half_detection"][0, i] = 1.0
        elif not pre:
            out["conditional_second_half_detection"][0, i] = 0.0
    for label, (start, end) in WINDOWS.items():
        lo, hi = min(start, horizon), min(end, horizon)
        if hi <= lo:
            out[f"{label}_pass"] = np.full((1, episodes), np.nan)
            out[f"{label}_accuracy"] = np.full((1, episodes), np.nan)
        else:
            out[f"{label}_pass"] = passed[None, :, lo:hi].mean(axis=2)
            out[f"{label}_accuracy"] = correct[None, :, lo:hi].mean(axis=2)
    return out


def validate_sources():
    status = json.loads((SOURCE_R12 / "status.json").read_text(encoding="utf-8"))
    meta = json.loads((SOURCE_R12 / "metadata.json").read_text(encoding="utf-8"))
    if status.get("state") != "complete" or meta.get("round") != 12:
        raise ValueError("Round 12 must be complete")
    r8meta = json.loads((ROOT / "run_20261127_round8" / "metadata.json").read_text(encoding="utf-8"))
    historical = sim.load_historical_proxy()
    if historical["sha256"] != meta["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy changed")
    for path in (Path(r8.__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.comp.__file__)):
        if r1.file_hash(path) != r8meta["code_sha256"].get(path.name):
            raise ValueError(f"Round-8 dependency changed: {path.name}")
    if r1.file_hash(Path(r10.__file__)) != meta["code_sha256"].get(Path(r10.__file__).name):
        raise ValueError("Round-10 source changed")
    if r1.file_hash(Path(r11.__file__)) != meta["code_sha256"].get(Path(r11.__file__).name):
        raise ValueError("Round-11 source changed")
    if r1.file_hash(Path(r12.__file__)) != meta["code_sha256"].get(Path(r12.__file__).name):
        raise ValueError("Round-12 source changed")
    threshold_r11 = json.loads((SOURCE_R12 / "selected_parameters.json").read_text(encoding="utf-8"))
    if float(threshold_r11["alarm_threshold"]) != float(meta["parameters"]["alarm_threshold"]):
        raise ValueError("Round-12 threshold metadata mismatch")
    hist = sim.load_historical_proxy()
    proxy = np.array([hist["counts"][op]["rate"] for op in sim.OPERATIONS], dtype=np.float64)
    return meta, hist, proxy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_20261129_round13_predictive_cusum")
    parser.add_argument("--threshold-calibration-episodes", type=int, default=512)
    parser.add_argument("--rate-calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.threshold_calibration_episodes, args.rate_calibration_episodes,
           args.dev_episodes, args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("invalid stage counts or bootstrap count")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    source_meta, historical, proxy = validate_sources()
    scenarios = r12.scenario_map()
    counts = {
        "threshold_calibration": args.threshold_calibration_episodes,
        "rate_calibration": args.rate_calibration_episodes,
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
        raise ValueError("stage seeds overlap")

    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "threshold_calibration"})
    stable_ids = [sid for sid, sc in scenarios.items() if not sc["drift"]]
    threshold_episode_rows = []
    threshold_condition_rows = []
    null_max = []
    for sid in stable_ids:
        sc = scenarios[sid]
        cfg = sim.Config(episodes=counts["threshold_calibration"], horizon=120,
                         seed=STAGE_SEEDS["threshold_calibration"], bootstrap=args.bootstrap)
        world = r1.make_data(cfg, sc, seeds["threshold_calibration"][sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        monitor = run_page_bf_cusum(cfg, world, rates, alarm_threshold=100.0, gate_gain=0.0)
        maxima = monitor["max_signal"][0]
        null_max.extend(maxima.tolist())
        for ep, value in enumerate(maxima):
            threshold_episode_rows.append({
                "scenario": sid, "episode_id": ep, "world_seed": seeds["threshold_calibration"][sid],
                "episode_max_cusum_log_bf": float(value),
            })
        print(f"threshold calibration {sid}", flush=True)
    threshold = float(np.quantile(np.asarray(null_max, dtype=np.float64),
                                  1.0 - TARGET_FWER, method="higher"))
    for sid in stable_ids:
        vals = np.array([x["episode_max_cusum_log_bf"] for x in threshold_episode_rows
                         if x["scenario"] == sid], dtype=np.float64)
        threshold_condition_rows.append({
            "scenario": sid, "episodes": int(vals.size), "mean_max": float(vals.mean()),
            "threshold_pooled": threshold,
            "empirical_fwer_calibration": float((vals > threshold).mean()),
            "target_fwer": TARGET_FWER,
        })
    write_csv(args.out / "threshold_calibration_episodes.csv", threshold_episode_rows)
    write_csv(args.out / "threshold_calibration_summary.csv", threshold_condition_rows)
    r1.write_json(args.out / "selected_parameters.json", {
        "hazard": HAZARD, "delta_downward": DELTA, "alternative_floor": ALT_FLOOR,
        "target_episode_fwer": TARGET_FWER, "alarm_threshold": threshold,
        "eta0": ETA0, "gate_gain": GATE_GAIN, "temperature": TEMPERATURE,
    })

    r1.write_json(args.out / "status.json", {"state": "running", "stage": "rate_calibration"})
    eta_condition_means = []
    rate_rows = []
    rate_episode_rows = []
    for sid, sc in scenarios.items():
        cfg = sim.Config(episodes=counts["rate_calibration"], horizon=120,
                         seed=STAGE_SEEDS["rate_calibration"], bootstrap=args.bootstrap)
        world = r1.make_data(cfg, sc, seeds["rate_calibration"][sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = run_page_bf_cusum(cfg, world, rates, alarm_threshold=threshold)
        eta_condition_means.append(safe_mean(result["mean_eta"][0]))
        rate_rows.append({
            "scenario": sid, "episodes": cfg.episodes, "world_seed": seeds["rate_calibration"][sid],
            "mean_eta": safe_mean(result["mean_eta"][0]),
            "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
            "episode_any_trigger": safe_mean(result["any_trigger"][0]),
            "mean_signal": safe_mean(result["mean_signal"][0]),
        })
        for ep in range(cfg.episodes):
            rate_episode_rows.append({
                "scenario": sid, "episode_id": ep, "world_seed": seeds["rate_calibration"][sid],
                "mean_eta": float(result["mean_eta"][0, ep]),
                "trigger_fraction": float(result["trigger_fraction"][0, ep]),
                "episode_any_trigger": bool(result["any_trigger"][0, ep]),
                "max_signal": float(result["max_signal"][0, ep]),
            })
        print(f"rate calibration {sid}", flush=True)
    matched_eta = float(np.mean(eta_condition_means))
    fixed_config = {"eta": matched_eta, "temperature": TEMPERATURE}
    anchor_config = {"eta0": 0.5, "kappa": 0.5, "tau": 0.1,
                     "temperature": TEMPERATURE}
    write_csv(args.out / "rate_calibration_conditions.csv", rate_rows)
    write_csv(args.out / "rate_calibration_episodes.csv", rate_episode_rows)

    pair_metrics = ("all_pass", "all_accuracy", "immediate_pass", "post_early_pass",
                    "post_late_pass", "brier")
    for stage in ("dev", "evaluation"):
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        cfg = sim.Config(episodes=counts[stage], horizon=120, seed=STAGE_SEEDS[stage],
                         bootstrap=args.bootstrap)
        metrics_rows = []
        episode_rows = []
        step_rows = []
        pairs_rows = []
        macro_rows = []
        pair_diffs = {metric: {} for metric in pair_metrics}
        for sid, sc in scenarios.items():
            world = r1.make_data(cfg, sc, seeds[stage][sid])
            rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            candidate = r11.attach_common_trigger_diagnostics(
                run_page_bf_cusum(cfg, world, rates, alarm_threshold=threshold)
            )
            anchor = r11.attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "anchor", anchor_config, world, rates)
            )
            fixed = r11.attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "fixed", fixed_config, world, rates)
            )
            for method, result in (("page_predictive_cusum", candidate),
                                   ("r8_anchor", anchor), ("matched_fixed", fixed)):
                metrics_rows.append({
                    "scenario": sid, "method": method, "episodes": cfg.episodes,
                    "world_seed": seeds[stage][sid],
                    "all_pass": safe_mean(result["all_pass"][0]),
                    "all_accuracy": safe_mean(result["all_accuracy"][0]),
                    "mean_eta": safe_mean(result["mean_eta"][0]),
                    "brier": safe_mean(result["brier"][0]),
                    "mean_prediction": safe_mean(result["p0_trace"][0])
                        if "p0_trace" in result else safe_mean(result["pred_trace"][0]),
                    "observed_pass_rate": safe_mean(result["passed_trace"][0]),
                    "prediction_bias": safe_mean(result["prediction_bias"][0]),
                    "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
                    "episode_any_trigger": safe_mean(result["any_trigger"][0]),
                    "pre_trigger_fraction": safe_mean(result["pre_trigger_fraction"][0]),
                    "second_half_trigger_fraction": safe_mean(result["second_half_trigger_fraction"][0]),
                    "second_half_detection_given_no_pre": safe_mean(
                        result["conditional_second_half_detection"][0]),
                    "first_second_half_trigger": safe_mean(result["first_second_half_trigger"][0]),
                    "mean_signal": safe_mean(result["mean_signal"][0])
                        if "mean_signal" in result else math.nan,
                    "episode_max_signal": safe_mean(result["max_signal"][0])
                        if "max_signal" in result else math.nan,
                })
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
                        "second_half_trigger_fraction": float(result["second_half_trigger_fraction"][0, ep]),
                        "second_half_detection_given_no_pre": float(
                            result["conditional_second_half_detection"][0, ep]),
                        "first_second_half_trigger": float(
                            result["first_second_half_trigger"][0, ep]),
                        "mean_signal": float(result["mean_signal"][0, ep])
                            if "mean_signal" in result else math.nan,
                        "max_signal": float(result["max_signal"][0, ep])
                            if "max_signal" in result else math.nan,
                    })
                for t in range(cfg.horizon):
                    step_rows.append({
                        "scenario": sid, "method": method, "t": t,
                        "mean_pass": float(result["passed_trace"][0, :, t].mean()),
                        "mean_accuracy": float(result["correct_trace"][0, :, t].mean()),
                        "mean_eta": float(result["eta_trace"][0, :, t].mean()),
                        "mean_signal": (
                            float(result["signal_trace"][0, :, t].mean())
                            if "signal_trace" in result else math.nan
                        ),
                        "mean_llr_increment": (
                            float(result["increment_trace"][0, :, t].mean())
                            if "increment_trace" in result else math.nan
                        ),
                        "mean_null_probability": (
                            float(result["p0_trace"][0, :, t].mean())
                            if "p0_trace" in result else math.nan
                        ),
                        "mean_alt_probability": (
                            float(result["p1_trace"][0, :, t].mean())
                            if "p1_trace" in result else math.nan
                        ),
                        "trigger_rate": float(result["trigger_trace"][0, :, t].mean()),
                        "episodes": cfg.episodes,
                    })

            for metric in pair_metrics:
                diff = candidate[metric][0] - fixed[metric][0]
                pair_diffs[metric][sid] = diff
                mean, lo, hi = r8.paired_ci(
                    diff, STAGE_SEEDS[stage] + len(pairs_rows) + 100, args.bootstrap
                )
                pairs_rows.append({
                    "candidate": "page_predictive_cusum", "baseline": "matched_fixed",
                    "scenario": sid, "metric": metric, "difference": mean,
                    "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                    "independent_unit": "paired episode",
                })
            diff = candidate["all_pass"][0] - anchor["all_pass"][0]
            mean, lo, hi = r8.paired_ci(diff, STAGE_SEEDS[stage] + 909, args.bootstrap)
            pairs_rows.append({
                "candidate": "page_predictive_cusum", "baseline": "r8_anchor",
                "scenario": sid, "metric": "all_pass", "difference": mean,
                "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                "independent_unit": "paired episode",
            })
            print(f"{stage} {sid}", flush=True)

        for metric, by_scene in pair_diffs.items():
            mean, lo, hi = r8.macro_ci(
                by_scene, STAGE_SEEDS[stage] + 500000 + len(macro_rows), args.bootstrap
            )
            macro_rows.append({
                "candidate": "page_predictive_cusum", "baseline": "matched_fixed",
                "metric": metric, "difference": mean, "ci95_low": lo, "ci95_high": hi,
                "base_scenarios": 4, "modes_per_base": 2,
                "episodes_per_condition": cfg.episodes, "bootstrap_reps": args.bootstrap,
                "independent_unit": "paired episode within each fixed base world",
            })
        write_csv(args.out / f"{stage}_metrics.csv", metrics_rows)
        write_csv(args.out / f"{stage}_episode_metrics.csv", episode_rows)
        write_csv(args.out / f"{stage}_step_metrics.csv", step_rows)
        write_csv(args.out / f"{stage}_pairs.csv", pairs_rows)
        write_csv(args.out / f"{stage}_macro_pairs.csv", macro_rows)

    metadata = {
        "round": 13,
        "title": "Episode-FWER calibrated Page CUSUM of prequential predictive likelihood ratios",
        "one_changed_submodule": "Round 12 global BOCPD posterior remains the cell-specific continuation predictor. The alarm signal changes from posterior mass at run length zero gamma_t to Page's one-sided CUSUM of conditional log predictive likelihood ratios for a lower-throughput alternative.",
        "research_question": "Does accumulating signed conditional evidence against the current continuation model detect global mapping changes better than thresholding posterior change-point mass?",
        "math": {
            "p0": "sum_r R_old[r] * alpha_old[r,current_cell]/(alpha+beta), clipped to [1e-6,1-1e-6]",
            "p1": "clip(p0-0.40,0.05,0.95)",
            "llr": "b*log(p1/p0)+(1-b)*log((1-p1)/(1-p0))",
            "cusum": "S_t=max(0,S_{t-1}+llr_t)",
            "episode_stat": "M_i=max_t S_{i,t}",
            "threshold": "tau=empirical_quantile_higher(M_i stationary calibration episodes, .95)",
            "gate": "eta=clip(.5+.45*max(S_t-tau,0),.02,.95)",
        },
        "conditional_null_mean": "If b_t|history follows Bernoulli(p0_t), E[llr_t|history]=-KL(Bern(p0_t)||Bern(p1_t))<=0. If the alternative p1_t holds, the expected increment is KL(Bern(p1_t)||Bern(p0_t))>=0.",
        "alternative": {"kind": "lower success probability", "delta": DELTA, "floor": ALT_FLOOR},
        "threshold_protocol": "pooled episode-level 5% FWER calibrated on stationary worlds with fixed eta=.5; threshold is never fit on dev or evaluation",
        "parameters": {"hazard": HAZARD, "alarm_threshold": threshold,
                       "target_episode_fwer": TARGET_FWER, "eta0": ETA0,
                       "gate_gain": GATE_GAIN, "temperature": TEMPERATURE},
        "matched_fixed_eta": matched_eta,
        "counts": counts,
        "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": seeds,
        "scenarios": scenarios,
        "historical_proxy": historical,
        "source_round12_metadata_sha256": r1.file_hash(SOURCE_R12 / "metadata.json"),
        "source_round12_code_sha256": r1.file_hash(Path(r12.__file__)),
        "code_sha256": {
            p.name: r1.file_hash(p)
            for p in (Path(__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.__file__),
                      Path(r8.comp.__file__), Path(r10.__file__), Path(r11.__file__), Path(r12.__file__))
        },
        "statistics": {
            "main_unit": "episode", "bootstrap_reps": args.bootstrap,
            "macro": "equal across eight fixed conditions; paired episode resampling within each of four fixed base worlds",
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
