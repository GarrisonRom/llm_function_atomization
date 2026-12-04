#!/usr/bin/env python3
"""Round 10: replace the heuristic residual gate with Beta-Bernoulli BOCPD."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import iterative_tune_round1 as r1
import round8_gated_memory as r8
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "run_20261129_round9_signal"
BASE_SEED = 2026112910
STAGE_SEEDS = {
    "pilot": BASE_SEED + 1,
    "calibration": BASE_SEED + 2,
    "dev": BASE_SEED + 3,
    "evaluation": BASE_SEED + 4,
}
WINDOWS = r8.WINDOWS
ETA0 = 0.5
GATE_GAIN = 0.45
TEMPERATURE = 0.003125
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0
HAZARDS = (0.01, 0.025, 0.05, 0.1)


def scenario_map() -> dict[str, dict]:
    return {
        f"{name}__{mode}": {**scene, "outcome_mode": mode}
        for name, scene in sim.BASE_SCENARIOS.items()
        for mode in ("ideal_correct", "historical_sft_proxy")
    }


def safe_mean(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else math.nan


def run_bocpd(cfg: sim.Config, hazards: list[float], world: tuple,
              rates: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized Bernoulli BOCPD, one independent run-length state per cue/action.

    Arrays use [configuration, episode, cue, action, run_length]. The hazard is
    applied on each observation of that particular cue/action cell.
    """
    if not hazards or any(not 0.0 < h < 1.0 for h in hazards):
        raise ValueError("each hazard must be in (0,1)")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must contain four probabilities")
    goals, obs, _, ua, uo = world
    n_cfg, episodes, horizon = len(hazards), cfg.episodes, cfg.horizon
    if goals.shape != (episodes, horizon + 1) or obs.shape != (episodes, horizon + 1):
        raise ValueError("invalid world tensor shape")
    if ua.shape != (episodes, horizon) or uo.shape != (episodes, horizon):
        raise ValueError("invalid random-number tensor shape")

    n = n_cfg * episodes
    row = np.arange(n)
    episode = np.tile(np.arange(episodes), n_cfg)
    cfg_index = np.repeat(np.arange(n_cfg), episodes)
    hazard = np.asarray(hazards, dtype=np.float64)[cfg_index]
    max_run = horizon + 1

    memory = np.zeros((n, 4, 4), dtype=np.float64)
    run_prob = np.zeros((n, 4, 4, max_run), dtype=np.float64)
    run_prob[..., 0] = 1.0
    alpha = np.full((n, 4, 4, max_run), PRIOR_ALPHA, dtype=np.float64)
    beta = np.full((n, 4, 4, max_run), PRIOR_BETA, dtype=np.float64)

    actions = np.empty((n, horizon), dtype=np.int8)
    passed_trace = np.empty((n, horizon), dtype=np.float32)
    correct_trace = np.empty((n, horizon), dtype=np.float32)
    eta_trace = np.empty((n, horizon), dtype=np.float32)
    cp_trace = np.empty((n, horizon), dtype=np.float32)
    pred_trace = np.empty((n, horizon), dtype=np.float32)
    trigger_trace = np.empty((n, horizon), dtype=bool)

    for t in range(horizon):
        cue = obs[episode, t]
        target = goals[episode, t]
        action = r8.comp.categorical_softmax(
            memory[row, cue] / TEMPERATURE, ua[episode, t], 1.0
        )
        mem0 = memory[row, cue, action].copy()
        passed = (action == target) & (uo[episode, t] < rates[target])
        b = passed.astype(np.float64)

        # Pre-outcome predictive probability under the run-length mixture.
        old_prob = run_prob[row, cue, action, :].copy()
        old_alpha = alpha[row, cue, action, :].copy()
        old_beta = beta[row, cue, action, :].copy()
        run_success_probability = old_alpha / (old_alpha + old_beta)
        p_predict = (
            hazard * 0.5
            + (1.0 - hazard) * np.sum(old_prob * run_success_probability, axis=1)
        )
        p_predict = np.clip(p_predict, 0.0, 1.0)

        # Growth likelihood under each existing run, and a fresh Beta(1,1) run.
        likelihood = np.where(
            b[:, None] > 0.5,
            run_success_probability,
            1.0 - run_success_probability,
        )
        # A run of length horizon cannot grow: the fixed state vector has
        # bins 0..horizon, so only old bins 0..horizon-1 shift right.
        growth = (1.0 - hazard[:, None]) * old_prob[:, :-1] * likelihood[:, :-1]
        cp_unnormalized = hazard * 0.5 * old_prob.sum(axis=1)
        normalizer = cp_unnormalized + growth.sum(axis=1)
        if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0.0):
            raise FloatingPointError(f"invalid BOCPD normalization at t={t}")
        cp_probability = cp_unnormalized / normalizer

        new_prob = np.zeros_like(old_prob)
        new_prob[:, 0] = cp_probability
        new_prob[:, 1:] = growth / normalizer[:, None]
        new_alpha = np.empty_like(old_alpha)
        new_beta = np.empty_like(old_beta)
        new_alpha[:, 0] = PRIOR_ALPHA + b
        new_beta[:, 0] = PRIOR_BETA + (1.0 - b)
        new_alpha[:, 1:] = old_alpha[:, :-1] + b[:, None]
        new_beta[:, 1:] = old_beta[:, :-1] + (1.0 - b[:, None])

        # The posterior changepoint probability from b_t controls this update.
        eta = np.clip(ETA0 + GATE_GAIN * np.maximum(cp_probability - hazard, 0.0),
                      0.02, 0.95)
        memory[row, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)

        run_prob[row, cue, action, :] = new_prob
        alpha[row, cue, action, :] = new_alpha
        beta[row, cue, action, :] = new_beta

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta
        cp_trace[:, t] = cp_probability
        pred_trace[:, t] = p_predict
        trigger_trace[:, t] = cp_probability > hazard

    actions = actions.reshape(n_cfg, episodes, horizon)
    passed_trace = passed_trace.reshape(n_cfg, episodes, horizon)
    correct_trace = correct_trace.reshape(n_cfg, episodes, horizon)
    eta_trace = eta_trace.reshape(n_cfg, episodes, horizon)
    cp_trace = cp_trace.reshape(n_cfg, episodes, horizon)
    pred_trace = pred_trace.reshape(n_cfg, episodes, horizon)
    trigger_trace = trigger_trace.reshape(n_cfg, episodes, horizon)

    out = {
        "actions": actions,
        "passed": passed_trace,
        "correct": correct_trace,
        "passed_trace": passed_trace,
        "correct_trace": correct_trace,
        "eta_trace": eta_trace,
        "cp_trace": cp_trace,
        "pred_trace": pred_trace,
        "trigger_trace": trigger_trace,
        "brier": ((passed_trace - pred_trace) ** 2).mean(axis=2),
        "prediction_bias": (pred_trace - passed_trace).mean(axis=2),
        "mean_eta": eta_trace.mean(axis=2),
        "mean_cp": cp_trace.mean(axis=2),
        "trigger_fraction": trigger_trace.mean(axis=2),
        "pre_trigger_fraction": trigger_trace[:, :, :min(60, horizon)].mean(axis=2),
        "second_half_trigger_fraction": trigger_trace[:, :, min(60, horizon):].mean(axis=2),
        "first_second_half_trigger": np.full((n_cfg, episodes), np.nan),
    }
    for j in range(n_cfg):
        for i in range(episodes):
            idx = np.flatnonzero(trigger_trace[j, i, min(60, horizon):])
            if idx.size:
                out["first_second_half_trigger"][j, i] = float(idx[0])
    for label, (start, end) in WINDOWS.items():
        out[f"{label}_pass"] = passed_trace[:, :, start:end].mean(axis=2)
        out[f"{label}_accuracy"] = correct_trace[:, :, start:end].mean(axis=2)
    return out


def run_reference_trace(cfg: sim.Config, kind: str, config: dict,
                        world: tuple, rates: np.ndarray) -> dict[str, np.ndarray]:
    """Replay frozen Round-8 memory with per-step prediction/rate traces.

    This intentionally mirrors r8.memory so that Round 10 can record the
    baseline trajectories needed for proper Brier scoring and step diagnostics
    without changing the frozen Round-8 implementation.
    """
    if kind not in ("anchor", "fixed"):
        raise ValueError(kind)
    goals, obs, _, ua, uo = world
    episodes, horizon = cfg.episodes, cfg.horizon
    if goals.shape != (episodes, horizon + 1) or obs.shape != (episodes, horizon + 1):
        raise ValueError("invalid world shape")
    if ua.shape != (episodes, horizon) or uo.shape != (episodes, horizon):
        raise ValueError("invalid random-number shape")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must contain four probabilities")
    temperature = float(config["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if kind == "fixed":
        fixed_eta = float(config["eta"])
        if not np.isfinite(fixed_eta) or not 0.02 <= fixed_eta <= 0.95:
            raise ValueError("fixed eta out of range")
    else:
        eta0 = float(config["eta0"])
        kappa = float(config["kappa"])
        tau = float(config["tau"])
        if not (0.02 <= eta0 <= 0.95 and np.isfinite(kappa) and kappa >= 0
                and np.isfinite(tau) and 0 <= tau <= 1):
            raise ValueError("invalid anchor gate configuration")

    rows = np.arange(episodes)
    memory = np.zeros((episodes, 4, 4), dtype=np.float64)
    residual = np.zeros_like(memory)
    actions = np.empty((episodes, horizon), dtype=np.int8)
    passed_trace = np.empty((episodes, horizon), dtype=np.float32)
    correct_trace = np.empty((episodes, horizon), dtype=np.float32)
    eta_trace = np.empty((episodes, horizon), dtype=np.float32)
    pred_trace = np.empty((episodes, horizon), dtype=np.float32)
    trigger_trace = np.zeros((episodes, horizon), dtype=bool)

    for t in range(horizon):
        cue = obs[:, t]
        target = goals[:, t]
        action = r8.comp.categorical_softmax(
            memory[rows, cue] / temperature, ua[:, t], 1.0
        )
        mem0 = memory[rows, cue, action].copy()
        residual0 = residual[rows, cue, action].copy()
        if kind == "fixed":
            eta = np.full(episodes, fixed_eta, dtype=np.float64)
        else:
            eta = np.clip(eta0 + kappa * np.maximum(np.abs(residual0) - tau, 0.0),
                          0.02, 0.95)
            trigger_trace[:, t] = np.abs(residual0) > tau
        passed = (action == target) & (uo[:, t] < rates[target])
        b = passed.astype(np.float64)
        # The memory score is a signed exponentially weighted feedback mean;
        # mapping it to [0,1] gives the reference's pre-outcome pass forecast.
        pred_trace[:, t] = np.clip((mem0 + 1.0) / 2.0, 0.0, 1.0)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)
        residual[rows, cue, action] = 0.8 * residual0 + 0.2 * (b - (mem0 + 1.0) / 2.0)
        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta

    actions = actions[None, ...]
    passed_trace = passed_trace[None, ...]
    correct_trace = correct_trace[None, ...]
    eta_trace = eta_trace[None, ...]
    pred_trace = pred_trace[None, ...]
    trigger_trace = trigger_trace[None, ...]
    out = {
        "actions": actions,
        "passed": passed_trace,
        "correct": correct_trace,
        "passed_trace": passed_trace,
        "correct_trace": correct_trace,
        "eta_trace": eta_trace,
        "pred_trace": pred_trace,
        "trigger_trace": trigger_trace,
        "brier": ((passed_trace - pred_trace) ** 2).mean(axis=2),
        "prediction_bias": (pred_trace - passed_trace).mean(axis=2),
        "mean_eta": eta_trace.mean(axis=2),
        "mean_cp": np.full((1, episodes), np.nan),
        "trigger_fraction": trigger_trace.mean(axis=2),
        "second_half_trigger_fraction": trigger_trace[:, :, min(60, horizon):].mean(axis=2),
        "first_second_half_trigger": np.full((1, episodes), np.nan),
    }
    for i in range(episodes):
        idx = np.flatnonzero(trigger_trace[0, i, min(60, horizon):])
        if idx.size:
            out["first_second_half_trigger"][0, i] = float(idx[0])
    for label, (start, end) in WINDOWS.items():
        actual_end = min(end, horizon)
        actual_start = min(start, horizon)
        if actual_end <= actual_start:
            out[f"{label}_pass"] = np.full((1, episodes), np.nan)
            out[f"{label}_accuracy"] = np.full((1, episodes), np.nan)
        else:
            out[f"{label}_pass"] = passed_trace[:, :, actual_start:actual_end].mean(axis=2)
            out[f"{label}_accuracy"] = correct_trace[:, :, actual_start:actual_end].mean(axis=2)
    return out


def run_anchor_or_fixed(cfg: sim.Config, kind: str, config: dict,
                        world: tuple, rates: np.ndarray) -> dict[str, np.ndarray]:
    return run_reference_trace(cfg, kind, config, world, rates)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_20261129_round10_bocpd")
    parser.add_argument("--pilot-episodes", type=int, default=512)
    parser.add_argument("--calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.pilot_episodes, args.calibration_episodes, args.dev_episodes,
           args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("invalid episode or bootstrap count")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite: {args.out}")
    source_status = json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))
    if source_status.get("state") != "complete":
        raise ValueError("Round 9 source run is incomplete")
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if source_meta.get("round") != 9:
        raise ValueError("source metadata is not Round 9")
    historical = sim.load_historical_proxy()
    round8_meta = json.loads((ROOT / "run_20261127_round8" / "metadata.json").read_text(encoding="utf-8"))
    if historical["sha256"] != round8_meta["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy source changed")
    for path in (Path(r8.__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.comp.__file__)):
        expected = round8_meta["code_sha256"].get(path.name)
        if expected is None or r1.file_hash(path) != expected:
            raise ValueError(f"source code changed since Round 8: {path.name}")

    scenarios = scenario_map()
    counts = {
        "pilot": args.pilot_episodes,
        "calibration": args.calibration_episodes,
        "dev": args.dev_episodes,
        "evaluation": args.evaluation_episodes,
    }
    cfgs = {
        stage: sim.Config(episodes=counts[stage], horizon=120,
                          seed=STAGE_SEEDS[stage], bootstrap=args.bootstrap)
        for stage in STAGE_SEEDS
    }
    world_seeds = {
        stage: {sid: r1.world_seed(STAGE_SEEDS[stage], sid.split("__", 1)[0])
                for sid in scenarios}
        for stage in STAGE_SEEDS
    }
    seed_sets = [set(x.values()) for x in world_seeds.values()]
    if any(a & b for i, a in enumerate(seed_sets) for b in seed_sets[i + 1:]):
        raise ValueError("stage world seeds overlap")
    proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS])
    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "pilot"})

    anchor_config = {"eta0": 0.5, "kappa": 0.5, "tau": 0.1, "temperature": TEMPERATURE}
    pilot_scores = np.zeros(len(HAZARDS), dtype=np.float64)
    pilot_rows: list[dict] = []
    for sid, scenario in scenarios.items():
        cfg = cfgs["pilot"]
        world = r1.make_data(cfg, scenario, world_seeds["pilot"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = run_bocpd(cfg, list(HAZARDS), world, rates)
        means = result["all_pass"].mean(axis=1)
        pilot_scores += means / len(scenarios)
        for j, hazard in enumerate(HAZARDS):
            pilot_rows.append({
                "scenario": sid, "hazard": hazard, "all_pass": float(means[j]),
                "trigger_fraction": safe_mean(result["trigger_fraction"][j]),
                "mean_eta": safe_mean(result["mean_eta"][j]),
                "episodes": cfg.episodes, "world_seed": world_seeds["pilot"][sid],
            })
        print(f"pilot {sid}", flush=True)
    selected_index = int(np.argmax(pilot_scores))
    selected_hazard = float(HAZARDS[selected_index])
    selected = {
        "hazard": selected_hazard,
        "pilot_macro_pass": float(pilot_scores[selected_index]),
        "grid": list(HAZARDS),
        "index": selected_index,
        "eta0": ETA0,
        "kappa": GATE_GAIN,
        "temperature": TEMPERATURE,
    }
    write_csv(args.out / "pilot_config_results.csv", pilot_rows)
    r1.write_json(args.out / "selected_parameters.json", {"bocpd": selected, "r8_anchor": anchor_config})

    # Mean-rate matching is calculated on a separate calibration stage.
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "calibration"})
    eta_samples: list[float] = []
    calibration_rows: list[dict] = []
    calibration_episode_rows: list[dict] = []
    for sid, scenario in scenarios.items():
        cfg = cfgs["calibration"]
        world = r1.make_data(cfg, scenario, world_seeds["calibration"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = run_bocpd(cfg, [selected_hazard], world, rates)
        mean_eta = safe_mean(result["mean_eta"][0])
        eta_samples.append(mean_eta)
        calibration_rows.append({
            "scenario": sid, "mean_eta": mean_eta,
            "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
            "mean_cp_probability": safe_mean(result["mean_cp"][0]),
            "world_seed": world_seeds["calibration"][sid], "episodes": cfg.episodes,
        })
        for episode_id in range(cfg.episodes):
            calibration_episode_rows.append({
                "scenario": sid,
                "episode_id": episode_id,
                "world_seed": world_seeds["calibration"][sid],
                "mean_eta": float(result["mean_eta"][0, episode_id]),
                "trigger_fraction": float(result["trigger_fraction"][0, episode_id]),
                "mean_cp_probability": float(result["mean_cp"][0, episode_id]),
            })
        print(f"calibration {sid}", flush=True)
    matched_eta = float(np.mean(eta_samples))
    write_csv(args.out / "calibration_rate.csv", calibration_rows)
    write_csv(args.out / "calibration_episode_metrics.csv", calibration_episode_rows)
    selected["matched_fixed_eta"] = matched_eta
    r1.write_json(args.out / "selected_parameters.json", {"bocpd": selected, "r8_anchor": anchor_config})

    stage_configs = {
        "bocpd": selected,
        "r8_anchor": anchor_config,
        "matched_fixed": {"eta": matched_eta, "temperature": TEMPERATURE},
    }
    pair_metrics = ("all_pass", "all_accuracy", "immediate_pass", "post_early_pass",
                    "post_late_pass", "brier")
    for stage in ("dev", "evaluation"):
        cfg = cfgs[stage]
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        metrics_rows: list[dict] = []
        pairs_rows: list[dict] = []
        macro_rows: list[dict] = []
        step_rows: list[dict] = []
        episode_rows: list[dict] = []
        pair_diffs: dict[str, dict[str, np.ndarray]] = {
            metric: {} for metric in pair_metrics
        }
        for sid, scenario in scenarios.items():
            world = r1.make_data(cfg, scenario, world_seeds[stage][sid])
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            bocpd = run_bocpd(cfg, [selected_hazard], world, rates)
            anchor = run_anchor_or_fixed(cfg, "anchor", anchor_config, world, rates)
            fixed = run_anchor_or_fixed(cfg, "fixed", stage_configs["matched_fixed"], world, rates)

            method_results = {"bocpd": bocpd, "r8_anchor": anchor, "matched_fixed": fixed}
            for method, result in method_results.items():
                row = {
                    "scenario": sid, "method": method,
                    "all_pass": safe_mean(result["all_pass"][0]),
                    "all_accuracy": safe_mean(result["all_accuracy"][0]),
                    "mean_eta": safe_mean(result["mean_eta"][0]),
                    "brier": safe_mean(result["brier"][0]),
                    "mean_prediction": safe_mean(result["pred_trace"][0]),
                    "observed_pass_rate": safe_mean(result["passed_trace"][0]),
                    "prediction_bias": safe_mean(result["prediction_bias"][0]),
                    "episodes": cfg.episodes,
                    "world_seed": world_seeds[stage][sid],
                }
                if method == "bocpd":
                    row.update({
                        "mean_cp_probability": safe_mean(result["mean_cp"][0]),
                        "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
                        "second_half_trigger_fraction": safe_mean(result["second_half_trigger_fraction"][0]),
                        "first_second_half_trigger": safe_mean(result["first_second_half_trigger"][0]),
                    })
                else:
                    row.update({
                        "mean_cp_probability": math.nan,
                        "trigger_fraction": safe_mean(result["trigger_fraction"][0]),
                        "second_half_trigger_fraction": safe_mean(result["second_half_trigger_fraction"][0]),
                        "first_second_half_trigger": safe_mean(result["first_second_half_trigger"][0]),
                    })
                metrics_rows.append(row)

                for episode_id in range(cfg.episodes):
                    episode_row = {
                        "scenario": sid,
                        "method": method,
                        "episode_id": episode_id,
                        "world_seed": world_seeds[stage][sid],
                        "all_pass": float(result["all_pass"][0, episode_id]),
                        "all_accuracy": float(result["all_accuracy"][0, episode_id]),
                        "immediate_pass": float(result["immediate_pass"][0, episode_id]),
                        "post_early_pass": float(result["post_early_pass"][0, episode_id]),
                        "post_late_pass": float(result["post_late_pass"][0, episode_id]),
                        "brier": float(result["brier"][0, episode_id]),
                        "prediction_bias": float(result["prediction_bias"][0, episode_id]),
                        "observed_pass_rate": float(result["passed_trace"][0, episode_id].mean()),
                        "mean_prediction": float(result["pred_trace"][0, episode_id].mean()),
                        "mean_eta": float(result["mean_eta"][0, episode_id]),
                        "mean_cp_probability": float(result["mean_cp"][0, episode_id]),
                        "trigger_fraction": float(result["trigger_fraction"][0, episode_id]),
                        "second_half_trigger_fraction": float(
                            result["second_half_trigger_fraction"][0, episode_id]
                        ),
                        "first_second_half_trigger": float(
                            result["first_second_half_trigger"][0, episode_id]
                        ),
                    }
                    episode_rows.append(episode_row)

                for t in range(cfg.horizon):
                    if method == "bocpd":
                        trigger_rate = float(result["trigger_trace"][0, :, t].mean())
                        cp_mean = float(result["cp_trace"][0, :, t].mean())
                    else:
                        trigger_rate = float(result["trigger_trace"][0, :, t].mean())
                        cp_mean = math.nan
                    step_rows.append({
                        "scenario": sid, "method": method, "t": t,
                        "mean_pass": float(result["passed_trace"][0, :, t].mean()),
                        "mean_accuracy": float(result["correct_trace"][0, :, t].mean()),
                        "mean_eta": float(result["eta_trace"][0, :, t].mean()),
                        "trigger_rate": trigger_rate,
                        "mean_cp_probability": cp_mean,
                        "mean_prediction": float(result["pred_trace"][0, :, t].mean()),
                        "episodes": cfg.episodes,
                    })

            for metric in pair_metrics:
                diff = bocpd[metric][0] - fixed[metric][0]
                pair_diffs[metric][sid] = diff
                mean, lo, hi = r8.paired_ci(
                    diff, STAGE_SEEDS[stage] + len(pairs_rows) + 100,
                    args.bootstrap,
                )
                pairs_rows.append({
                    "candidate": "bocpd", "baseline": "matched_fixed",
                    "scenario": sid, "metric": metric,
                    "difference": mean, "ci95_low": lo, "ci95_high": hi,
                    "episodes": cfg.episodes, "independent_unit": "paired episode",
                })
            diff = bocpd["all_pass"][0] - anchor["all_pass"][0]
            mean, lo, hi = r8.paired_ci(diff, STAGE_SEEDS[stage] + 909, args.bootstrap)
            pairs_rows.append({
                "candidate": "bocpd", "baseline": "r8_anchor",
                "scenario": sid, "metric": "all_pass",
                "difference": mean, "ci95_low": lo, "ci95_high": hi,
                "episodes": cfg.episodes, "independent_unit": "paired episode",
            })
            print(f"{stage} {sid}", flush=True)

        for metric, by_scene in pair_diffs.items():
            mean, lo, hi = r8.macro_ci(
                by_scene, STAGE_SEEDS[stage] + 500000 + len(macro_rows),
                args.bootstrap,
            )
            macro_rows.append({
                "candidate": "bocpd", "baseline": "matched_fixed",
                "metric": metric, "difference": mean,
                "ci95_low": lo, "ci95_high": hi,
                "base_scenarios": 4, "modes_per_base": 2,
                "episodes_per_condition": cfg.episodes,
                "bootstrap_reps": args.bootstrap,
                "independent_unit": "paired episode within each fixed base world",
            })
        write_csv(args.out / f"{stage}_metrics.csv", metrics_rows)
        write_csv(args.out / f"{stage}_pairs.csv", pairs_rows)
        write_csv(args.out / f"{stage}_macro_pairs.csv", macro_rows)
        write_csv(args.out / f"{stage}_step_metrics.csv", step_rows)
        write_csv(args.out / f"{stage}_episode_metrics.csv", episode_rows)

    metadata = {
        "round": 10,
        "method": "Beta-Bernoulli Bayesian online changepoint probability gates action-conditioned feedback-memory rate",
        "hypothesis": "The residual gate is biased because the policy's selected-action prediction is miscalibrated; a posterior probability of a cell-specific outcome change may be more selective than a fixed-threshold residual.",
        "symbols": {
            "cue_action_cells": 16,
            "run_length_state": "one normalized posterior distribution over run length per episode and cue-action cell",
            "hazard_clock": "one Bernoulli hazard trial per observation of that cue-action cell",
            "beta_prior": [PRIOR_ALPHA, PRIOR_BETA],
            "eta0": ETA0, "kappa": GATE_GAIN, "temperature": TEMPERATURE,
            "hazard_grid": list(HAZARDS),
        },
        "selected": selected,
        "stage_configs": {s: asdict(cfg) for s, cfg in cfgs.items()},
        "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": world_seeds,
        "scenarios": scenarios,
        "historical_proxy": historical,
        "source_round8_metadata_sha256": r1.file_hash(ROOT / "run_20261127_round8" / "metadata.json"),
        "source_round9_metadata_sha256": r1.file_hash(SOURCE / "metadata.json"),
        "code_sha256": {
            p.name: r1.file_hash(p)
            for p in (Path(__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.__file__), Path(r8.comp.__file__))
        },
        "brier_definition": "per episode, arithmetic mean over global time steps of (observed simulated pass - pre-outcome predicted pass probability)^2; episode scores are then averaged. BOCPD uses its pre-observation Beta-Bernoulli mixture forecast; memory baselines use clip((pre-outcome signed feedback memory + 1)/2,0,1).",
        "independent_unit": "episode; macro bootstrap jointly resamples paired episodes across the two feedback modes within each of four fixed base worlds",
        "selection": "hazard selected only on pilot macro pass rate; mean-rate fixed baseline calibrated on independent calibration episodes; evaluation is independent",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    r1.write_json(args.out / "metadata.json", metadata)
    r1.write_json(args.out / "status.json", {
        "state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()
    })
    print(json.dumps({"state": "complete", "out": str(args.out),
                      "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
