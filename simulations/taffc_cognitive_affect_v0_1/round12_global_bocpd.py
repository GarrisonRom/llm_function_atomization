#!/usr/bin/env python3
"""Round 12: one global changepoint posterior with cell-specific outcome rates."""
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
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE_R10 = ROOT / "run_20261129_round10_bocpd"
SOURCE_R11 = ROOT / "run_20261129_round11_false_alarm"
STAGE_SEEDS = {
    "threshold_calibration": 2026112931,
    "rate_calibration": 2026112932,
    "dev": 2026112933,
    "evaluation": 2026112934,
}
HAZARD = 0.01
TARGET_FWER = 0.05
ETA0 = 0.5
GATE_GAIN = 0.45
TEMPERATURE = 0.003125
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0
WINDOWS = r8.WINDOWS


def safe_mean(values) -> float:
    x = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else math.nan


def run_global_bocpd(cfg: sim.Config, world: tuple, rates: np.ndarray,
                     alarm_threshold: float, gate_gain: float = GATE_GAIN) -> dict[str, np.ndarray]:
    """Global BOCPD over one shared regime; cue-action rates are regime-specific.

    Shapes: run_prob[E,T+1], alpha/beta[E,T+1,4,4], memory[E,4,4].
    The run-length clock advances once per global timestep. The action-conditioned
    Bernoulli likelihood at the currently observed cell updates the shared
    changepoint posterior, while every run-length branch carries Beta counts for
    all 16 cue-action cells.
    """
    if not np.isfinite(alarm_threshold) or not 0 <= alarm_threshold <= 1:
        raise ValueError("alarm threshold must be a finite probability")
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
    alpha = np.full((episodes, horizon + 1, 4, 4), PRIOR_ALPHA, dtype=np.float32)
    beta = np.full((episodes, horizon + 1, 4, 4), PRIOR_BETA, dtype=np.float32)

    actions = np.empty((episodes, horizon), dtype=np.int8)
    passed_trace = np.empty((episodes, horizon), dtype=np.float32)
    correct_trace = np.empty((episodes, horizon), dtype=np.float32)
    eta_trace = np.empty((episodes, horizon), dtype=np.float32)
    cp_trace = np.empty((episodes, horizon), dtype=np.float32)
    pred_trace = np.empty((episodes, horizon), dtype=np.float32)
    trigger_trace = np.empty((episodes, horizon), dtype=bool)
    visit_trace = np.empty((episodes, horizon), dtype=np.int8)

    for t in range(horizon):
        cue = obs[:, t]
        target = goals[:, t]
        action = r8.comp.categorical_softmax(memory[rows, cue] / TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        passed = (action == target) & (uo[:, t] < rates[target])
        b = passed.astype(np.float64)

        old_prob = run_prob
        old_alpha_cell = alpha[rows, :, cue, action].astype(np.float64)
        old_beta_cell = beta[rows, :, cue, action].astype(np.float64)
        q_run = old_alpha_cell / (old_alpha_cell + old_beta_cell)
        pred = HAZARD * 0.5 + (1.0 - HAZARD) * np.sum(old_prob * q_run, axis=1)
        pred = np.clip(pred, 0.0, 1.0)

        likelihood = np.where(b[:, None] > 0.5, q_run, 1.0 - q_run)
        cp_unnorm = HAZARD * 0.5 * old_prob.sum(axis=1)
        growth = (1.0 - HAZARD) * old_prob[:, :-1] * likelihood[:, :-1]
        normalizer = cp_unnorm + growth.sum(axis=1)
        if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0.0):
            raise FloatingPointError(f"invalid global BOCPD normalization at t={t}")
        cp_prob = cp_unnorm / normalizer

        new_prob = np.zeros_like(old_prob)
        new_prob[:, 0] = cp_prob
        new_prob[:, 1:] = growth / normalizer[:, None]

        # Restart branch resets all 16 cell-specific Beta counts, then updates
        # only the observed cell with this first feedback in the new regime.
        new_alpha = np.ones_like(alpha)
        new_beta = np.ones_like(beta)
        new_alpha[:, 0, rows * 0 + cue, action] = 1.0 + b.astype(np.float32)
        new_beta[:, 0, rows * 0 + cue, action] = 1.0 + (1.0 - b).astype(np.float32)
        # Growth branches copy the prior segment statistics, then update the
        # currently observed cue-action cell in each branch.
        new_alpha[:, 1:] = alpha[:, :-1]
        new_beta[:, 1:] = beta[:, :-1]
        ep_idx = rows[:, None]
        run_idx = np.arange(1, horizon + 1, dtype=np.int64)[None, :]
        new_alpha[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            alpha[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + b[:, None]
        )
        new_beta[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            beta[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + (1.0 - b[:, None])
        )

        trigger = cp_prob > alarm_threshold
        eta = np.clip(ETA0 + gate_gain * np.maximum(cp_prob - alarm_threshold, 0.0),
                      0.02, 0.95)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)
        run_prob = new_prob
        alpha = new_alpha
        beta = new_beta

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta
        cp_trace[:, t] = cp_prob
        pred_trace[:, t] = pred
        trigger_trace[:, t] = trigger
        visit_trace[:, t] = cue * 4 + action

    return summarize_global(actions, passed_trace, correct_trace, eta_trace,
                           cp_trace, pred_trace, trigger_trace, visit_trace)


def summarize_global(actions: np.ndarray, passed: np.ndarray, correct: np.ndarray,
                     eta: np.ndarray, cp: np.ndarray, prediction: np.ndarray,
                     trigger: np.ndarray, visited_cell: np.ndarray) -> dict[str, np.ndarray]:
    episodes, horizon = passed.shape
    passed64 = passed.astype(np.float64)
    out = {
        "actions": actions[None, ...],
        "passed": passed[None, ...],
        "correct": correct[None, ...],
        "passed_trace": passed[None, ...],
        "correct_trace": correct[None, ...],
        "eta_trace": eta[None, ...],
        "cp_trace": cp[None, ...],
        "pred_trace": prediction[None, ...],
        "trigger_trace": trigger[None, ...],
        "visited_cell_trace": visited_cell[None, ...],
        "brier": ((passed64 - prediction) ** 2).mean(axis=1, keepdims=True).T,
        "prediction_bias": (prediction - passed64).mean(axis=1, keepdims=True).T,
        "mean_eta": eta.mean(axis=1, keepdims=True).T,
        "mean_cp": cp.mean(axis=1, keepdims=True).T,
        "trigger_fraction": trigger.mean(axis=1, keepdims=True).T,
        "pre_trigger_fraction": trigger[:, :min(60, horizon)].mean(axis=1, keepdims=True).T,
        "second_half_trigger_fraction": trigger[:, min(60, horizon):].mean(axis=1, keepdims=True).T,
        "any_trigger": trigger.any(axis=1, keepdims=True).T,
        "any_pre_trigger": trigger[:, :min(60, horizon)].any(axis=1, keepdims=True).T,
        "any_second_half_trigger": trigger[:, min(60, horizon):].any(axis=1, keepdims=True).T,
        "conditional_second_half_detection": np.full((1, episodes), np.nan),
        "first_second_half_trigger": np.full((1, episodes), np.nan),
        "max_cp": cp.max(axis=1, keepdims=True).T,
    }
    for i in range(episodes):
        pre = trigger[i, :min(60, horizon)].any()
        post_idx = np.flatnonzero(trigger[i, min(60, horizon):])
        if post_idx.size:
            out["first_second_half_trigger"][0, i] = float(post_idx[0])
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


def scenario_map() -> dict[str, dict]:
    return r10.scenario_map()


def validate_sources() -> tuple[dict, dict, np.ndarray]:
    status10 = json.loads((SOURCE_R10 / "status.json").read_text(encoding="utf-8"))
    meta10 = json.loads((SOURCE_R10 / "metadata.json").read_text(encoding="utf-8"))
    status11 = json.loads((SOURCE_R11 / "status.json").read_text(encoding="utf-8"))
    meta11 = json.loads((SOURCE_R11 / "metadata.json").read_text(encoding="utf-8"))
    if status10.get("state") != "complete" or meta10.get("round") != 10:
        raise ValueError("Round 10 must be complete")
    if status11.get("state") != "complete" or meta11.get("round") != 11:
        raise ValueError("Round 11 must be complete")
    r8meta = json.loads((ROOT / "run_20261127_round8" / "metadata.json").read_text(encoding="utf-8"))
    historical = sim.load_historical_proxy()
    if historical["sha256"] != meta10["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy changed")
    for path in (Path(r8.__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.comp.__file__)):
        if r1.file_hash(path) != r8meta["code_sha256"].get(path.name):
            raise ValueError(f"Round-8 dependency changed: {path.name}")
    if r1.file_hash(Path(r10.__file__)) != meta10["code_sha256"].get(Path(r10.__file__).name):
        raise ValueError("Round-10 baseline replay source changed")
    if r1.file_hash(Path(r11.__file__)) != meta11["code_sha256"].get(Path(r11.__file__).name):
        raise ValueError("Round-11 threshold design source changed")
    threshold = float(meta11["selected"]["alarm_threshold"])
    if not 0 < threshold < 1:
        raise ValueError("invalid Round-11 threshold")
    proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS],
                     dtype=np.float64)
    return meta10, meta11, proxy


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_20261129_round12_global_bocpd")
    parser.add_argument("--threshold-calibration-episodes", type=int, default=512)
    parser.add_argument("--rate-calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.threshold_calibration_episodes, args.rate_calibration_episodes,
           args.dev_episodes, args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("invalid stage counts")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    meta10, meta11, proxy = validate_sources()
    threshold = float(meta11["selected"]["alarm_threshold"])
    scenarios = scenario_map()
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
        raise ValueError("stage world seeds overlap")

    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "threshold_calibration"})

    stable_ids = [sid for sid, sc in scenarios.items() if not sc["drift"]]
    null_maxima: list[float] = []
    threshold_rows: list[dict] = []
    for sid in stable_ids:
        sc = scenarios[sid]
        cfg = sim.Config(episodes=counts["threshold_calibration"], horizon=120,
                         seed=STAGE_SEEDS["threshold_calibration"], bootstrap=args.bootstrap)
        world = r1.make_data(cfg, sc, seeds["threshold_calibration"][sid])
        rates = proxy if sc["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        monitor = run_global_bocpd(cfg, world, rates, alarm_threshold=1.0, gate_gain=0.0)
        maxima = monitor["max_cp"][0]
        null_maxima.extend(maxima.tolist())
        for ep, value in enumerate(maxima):
            threshold_rows.append({
                "scenario": sid, "episode_id": ep,
                "world_seed": seeds["threshold_calibration"][sid],
                "episode_max_global_cp": float(value),
            })
        print(f"threshold calibration {sid}", flush=True)
    threshold = float(np.quantile(np.asarray(null_maxima), 1.0 - TARGET_FWER,
                                  method="higher"))
    threshold_summary = []
    for sid in stable_ids:
        vals = np.array([r["episode_max_global_cp"] for r in threshold_rows
                         if r["scenario"] == sid], dtype=np.float64)
        threshold_summary.append({
            "scenario": sid, "episodes": len(vals), "mean_episode_max": float(vals.mean()),
            "threshold": threshold, "empirical_fwer": float(np.mean(vals > threshold)),
            "target_fwer": TARGET_FWER,
        })
    write_csv(args.out / "threshold_calibration_episodes.csv", threshold_rows)
    write_csv(args.out / "threshold_calibration_summary.csv", threshold_summary)
    r1.write_json(args.out / "selected_parameters.json", {
        "hazard_global_timestep": HAZARD, "alarm_threshold": threshold,
        "target_episode_fwer": TARGET_FWER, "eta0": ETA0, "kappa": GATE_GAIN,
        "temperature": TEMPERATURE, "round11_alarm_threshold_reference": meta11["selected"]["alarm_threshold"],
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
        result = run_global_bocpd(cfg, world, rates, alarm_threshold=threshold)
        eta_condition_means.append(safe_mean(result["mean_eta"][0]))
        rate_rows.append({
            "scenario": sid, "episodes": cfg.episodes, "world_seed": seeds["rate_calibration"][sid],
            "mean_eta": safe_mean(result["mean_eta"][0]),
            "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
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
    fixed_config = {"eta": matched_eta, "temperature": TEMPERATURE}
    anchor_config = {"eta0": 0.5, "kappa": 0.5, "tau": 0.1,
                     "temperature": TEMPERATURE}
    write_csv(args.out / "rate_calibration_conditions.csv", rate_rows)
    write_csv(args.out / "rate_calibration_episodes.csv", rate_episode_rows)

    pair_metrics = ("all_pass", "all_accuracy", "immediate_pass", "post_early_pass",
                    "post_late_pass", "brier")
    for stage in ("dev", "evaluation"):
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        cfg = sim.Config(episodes=counts[stage], horizon=120,
                         seed=STAGE_SEEDS[stage], bootstrap=args.bootstrap)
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
                run_global_bocpd(cfg, world, rates, alarm_threshold=threshold)
            )
            anchor = r11.attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "anchor", anchor_config, world, rates)
            )
            fixed = r11.attach_common_trigger_diagnostics(
                r10.run_reference_trace(cfg, "fixed", fixed_config, world, rates)
            )
            methods = (("global_bocpd_fwer", candidate), ("r8_anchor", anchor),
                       ("matched_fixed", fixed))
            for method, result in methods:
                metrics_rows.append({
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
                        result["conditional_second_half_detection"][0]),
                    "first_second_half_trigger": safe_mean(result["first_second_half_trigger"][0]),
                    "mean_cp_probability": safe_mean(result["mean_cp"][0]),
                    "episode_max_cp": safe_mean(result["max_cp"][0]),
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
                            if method == "global_bocpd_fwer" else math.nan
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
                    "candidate": "global_bocpd_fwer", "baseline": "matched_fixed",
                    "scenario": sid, "metric": metric, "difference": mean,
                    "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                    "independent_unit": "paired episode",
                })
            diff = candidate["all_pass"][0] - anchor["all_pass"][0]
            mean, lo, hi = r8.paired_ci(diff, STAGE_SEEDS[stage] + 909, args.bootstrap)
            pairs_rows.append({
                "candidate": "global_bocpd_fwer", "baseline": "r8_anchor",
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
                "candidate": "global_bocpd_fwer", "baseline": "matched_fixed",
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

    historical = sim.load_historical_proxy()
    metadata = {
        "round": 12,
        "title": "Shared global changepoint with cell-specific Bernoulli likelihoods",
        "one_changed_submodule": "The changepoint run-length posterior is shared across all 16 cue-action cells and advances on the global timestep. The Beta success-rate state remains cell-specific. Threshold and mean-rate are recalibrated under the unchanged episode-FWER protocol because posterior scales differ.",
        "hypothesis": "A global cue-target mapping change creates coordinated evidence across cue-action cells; a shared run-length posterior can accumulate this evidence more coherently than 16 independent cell-specific changepoint processes.",
        "tensor_shapes": {
            "memory": "[episode, cue=4, action=4]",
            "run_length_posterior": "[episode, global_run_length=121]",
            "cell_beta_alpha_beta": "[episode, global_run_length=121, cue=4, action=4]",
            "change_clock": "one hazard opportunity per global timestep",
        },
        "equations": {
            "action": "softmax(memory[cue,:]/temperature)",
            "segment_predictive": "mu[r,s,a]=alpha[r,s,a]/(alpha[r,s,a]+beta[r,s,a])",
            "global_predictive": "p_minus=H/2+(1-H)*sum_r R[r]*mu[r,current_cue,current_action]",
            "global_runlength_growth": "R_tilde[0]=H/2; R_tilde[r+1]=(1-H)*R[r]*BernoulliLikelihood(b|mu[r,current_cell])",
            "global_changepoint_probability": "gamma=R_new[0]",
            "episode_alarm_statistic": "M_i=max_t gamma_i,t",
            "threshold": "tau=empirical_quantile_higher(M_i among stationary threshold-calibration episodes, .95)",
            "gate": "eta=clip(.5+.45*max(gamma-tau,0),.02,.95)",
            "feedback_memory_update": "m_new=(1-eta)*m_old+eta*(2*b-1)",
        },
        "threshold_protocol": "same episode-level 5% empirical FWER calibration as Round 11; threshold value is recalibrated because the posterior is now global.",
        "parameters": {
            "hazard": HAZARD, "target_episode_fwer": TARGET_FWER,
            "alarm_threshold": threshold, "round11_threshold_for_reference_only": meta11["selected"]["alarm_threshold"],
            "eta0": ETA0, "gate_gain": GATE_GAIN, "temperature": TEMPERATURE,
            "beta_prior": [PRIOR_ALPHA, PRIOR_BETA],
        },
        "matched_fixed_eta": matched_eta,
        "stage_episode_counts": counts,
        "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": seeds,
        "scenarios": scenarios,
        "historical_proxy": historical,
        "source_round10_metadata_sha256": r1.file_hash(SOURCE_R10 / "metadata.json"),
        "source_round11_metadata_sha256": r1.file_hash(SOURCE_R11 / "metadata.json"),
        "code_sha256": {
            p.name: r1.file_hash(p)
            for p in (Path(__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.__file__),
                      Path(r8.comp.__file__), Path(r10.__file__), Path(r11.__file__))
        },
        "statistics": {
            "main_unit": "episode",
            "bootstrap": args.bootstrap,
            "macro_average": "equal across eight fixed conditions",
            "confidence_interval": "paired percentile bootstrap; macro resamples episodes within each fixed base world, pairing feedback modes",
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
