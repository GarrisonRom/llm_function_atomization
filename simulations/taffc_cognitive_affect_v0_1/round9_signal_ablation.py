#!/usr/bin/env python3
"""Round 9: controlled ablation of the feedback-residual signal module.

The outcome-memory table, action policy, update-rate family, and simulator are
held fixed. The 2x2 factors are (fast/shared vs. slow/separate reference) and
(EWMA vs. two-sided Page CUSUM). Round 8's selected gated policy is retained
as a frozen anchor. See ROUND9_SIGNAL_ABLATION_DESIGN.md.
"""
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
SOURCE = ROOT / "run_20261127_round8"
BASE_SEED = 2026112900
STAGE_SEEDS = {
    "pilot": BASE_SEED + 1,
    "calibration": BASE_SEED + 2,
    "dev": BASE_SEED + 3,
    "evaluation": BASE_SEED + 4,
}
WINDOWS = r8.WINDOWS
ETA0 = 0.5
GATE_GAIN = 0.5
TEMPERATURE = 0.003125
EWMA_ALPHA = 0.2
P_CLIP = (0.05, 0.95)

TUNED_METHODS = ("fast_ewma", "fast_cusum", "slow_ewma", "slow_cusum")
ALL_DYNAMIC = ("r8_anchor", *TUNED_METHODS)


def grid(method: str) -> list[dict[str, float]]:
    """Equal-size pilot grids; eta0, gain, and temperature remain fixed."""
    if method == "fast_ewma":
        return [{"threshold": x} for x in
                (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25,
                 1.5, 2.0, 2.5, 3.0, 4.0)]
    if method == "fast_cusum":
        return [{"drift": 0.5, "threshold": x} for x in
                (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0,
                 6.0, 8.0, 10.0, 12.0, 15.0)]
    if method == "slow_ewma":
        return [{"rho": rho, "threshold": h}
                for rho in (0.02, 0.05, 0.1)
                for h in (0.5, 1.0, 1.5, 2.0, 3.0)]
    if method == "slow_cusum":
        return [{"rho": rho, "drift": 0.5, "threshold": h}
                for rho in (0.02, 0.05, 0.1)
                for h in (1.0, 2.0, 3.0, 4.0, 5.0)]
    raise ValueError(f"unknown tuned method {method}")


def scenario_map() -> dict[str, dict]:
    return {
        f"{name}__{mode}": {**scene, "outcome_mode": mode}
        for name, scene in sim.BASE_SCENARIOS.items()
        for mode in ("ideal_correct", "historical_sft_proxy")
    }


def safe_probability(p: np.ndarray) -> np.ndarray:
    """Bound the plug-in Bernoulli variance away from zero for standardization."""
    return np.clip(p, P_CLIP[0], P_CLIP[1])


def run_signal(cfg: sim.Config, scenario: dict, method: str,
               configs: list[dict], world: tuple, rates: np.ndarray) -> dict[str, np.ndarray]:
    """Run configurations in parallel on common episodes and random numbers.

    State tensors are [configuration*episode, cue, action]. Only the selected
    (cue, action) cell is updated at a step. Returned episode arrays preserve
    the independent statistical unit.
    """
    if not configs:
        raise ValueError("configs cannot be empty")
    if method not in ("r8_anchor", "fast_ewma", "fast_cusum",
                      "slow_ewma", "slow_cusum", "fixed"):
        raise ValueError(f"unknown signal method {method}")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must contain four probabilities")
    goals, obs, _, ua, uo = world
    k_configs, episodes, horizon = len(configs), cfg.episodes, cfg.horizon
    if goals.shape != (episodes, horizon + 1) or obs.shape != (episodes, horizon + 1):
        raise ValueError("world has incompatible goal/observation shapes")
    if ua.shape != (episodes, horizon) or uo.shape != (episodes, horizon):
        raise ValueError("world has incompatible random-number shapes")

    n = k_configs * episodes
    row = np.arange(n)
    episode = np.tile(np.arange(episodes), k_configs)
    cidx = np.repeat(np.arange(k_configs), episodes)
    params = {
        name: np.asarray([float(c.get(name, 0.0)) for c in configs], dtype=np.float64)[cidx]
        for name in {"threshold", "drift", "rho", "eta"}
    }
    if method == "r8_anchor":
        params["threshold"][:] = 0.1
    if method == "fixed" and (np.any(params["eta"] < 0.02) or np.any(params["eta"] > 0.95)):
        raise ValueError("fixed eta must lie in [0.02, 0.95]")

    p_mem = np.zeros((n, 4, 4), dtype=np.float64)
    z_ewma = np.zeros((n, 4, 4), dtype=np.float64)
    cusum_pos = np.zeros((n, 4, 4), dtype=np.float64)
    cusum_neg = np.zeros((n, 4, 4), dtype=np.float64)
    p_ref = np.zeros((n, 4, 4), dtype=np.float64)
    actions = np.empty((n, horizon), dtype=np.int8)
    etas = np.empty((n, horizon), dtype=np.float32)
    signals = np.empty((n, horizon), dtype=np.float32)
    active = np.zeros((n, horizon), dtype=bool)
    predictions = np.empty((n, horizon), dtype=np.float32)

    for t in range(horizon):
        s = obs[episode, t]
        target = goals[episode, t]
        a = r8.comp.categorical_softmax(
            p_mem[row, s] / TEMPERATURE, ua[episode, t], 1.0
        )
        p0 = p_mem[row, s, a].copy()
        phat_mem = (p0 + 1.0) / 2.0
        if method in ("slow_ewma", "slow_cusum"):
            reference = p_ref[row, s, a].copy()
            prediction = (reference + 1.0) / 2.0
            phat = safe_probability(prediction)
        else:
            prediction = phat_mem
            phat = safe_probability(prediction)

        if method == "r8_anchor":
            signal = np.abs(z_ewma[row, s, a])
        elif method in ("fast_ewma", "slow_ewma"):
            signal = np.abs(z_ewma[row, s, a])
        elif method in ("fast_cusum", "slow_cusum"):
            signal = np.maximum(cusum_pos[row, s, a], cusum_neg[row, s, a])
        else:
            signal = np.zeros(n, dtype=np.float64)

        if method == "fixed":
            eta = params["eta"]
            gate_active = np.zeros(n, dtype=bool)
        else:
            eta = np.clip(
                ETA0 + GATE_GAIN * np.maximum(signal - params["threshold"], 0.0),
                0.02, 0.95,
            )
            gate_active = signal > params["threshold"]
        passed = (a == target) & (uo[episode, t] < rates[target])
        if method in ("fast_ewma", "fast_cusum", "slow_ewma", "slow_cusum"):
            # Variance-standardized Bernoulli innovation, with a declared
            # probability clamp; raw-residual R8 remains the frozen anchor.
            innovation = (passed.astype(np.float64) - phat) / np.sqrt(phat * (1.0 - phat))
        else:
            innovation = passed.astype(np.float64) - phat_mem

        p_mem[row, s, a] = (1.0 - eta) * p0 + eta * (2.0 * passed - 1.0)
        if method == "r8_anchor":
            z_ewma[row, s, a] = 0.8 * z_ewma[row, s, a] + 0.2 * innovation
        elif method in ("fast_ewma", "slow_ewma"):
            z_ewma[row, s, a] = (1.0 - EWMA_ALPHA) * z_ewma[row, s, a] + EWMA_ALPHA * innovation
        elif method in ("fast_cusum", "slow_cusum"):
            drift = params["drift"]
            old_pos = cusum_pos[row, s, a].copy()
            old_neg = cusum_neg[row, s, a].copy()
            cusum_pos[row, s, a] = np.maximum(0.0, old_pos + innovation - drift)
            cusum_neg[row, s, a] = np.maximum(0.0, old_neg - innovation - drift)

        if method in ("slow_ewma", "slow_cusum"):
            rho = params["rho"]
            old_ref = p_ref[row, s, a].copy()
            p_ref[row, s, a] = (1.0 - rho) * old_ref + rho * (2.0 * passed - 1.0)

        actions[:, t] = a
        etas[:, t] = eta
        signals[:, t] = signal
        active[:, t] = gate_active
        predictions[:, t] = prediction

    return summarize_episodes(
        actions.reshape(k_configs, episodes, horizon),
        etas.reshape(k_configs, episodes, horizon),
        signals.reshape(k_configs, episodes, horizon),
        active.reshape(k_configs, episodes, horizon),
        predictions.reshape(k_configs, episodes, horizon),
        world, rates,
    )


def summarize_episodes(actions: np.ndarray, etas: np.ndarray, signals: np.ndarray,
                       active: np.ndarray, predictions: np.ndarray, world: tuple,
                       rates: np.ndarray) -> dict[str, np.ndarray]:
    goals, _, _, _, uo = world
    correct = actions == goals[None, :, :-1]
    passed = correct & (uo[None, :, :] < rates[goals[None, :, :-1]])
    k, episodes, horizon = actions.shape
    out = {
        "actions": actions,
        "correct": correct,
        "passed": passed,
        "brier": ((passed.astype(np.float64) - predictions.astype(np.float64)) ** 2).mean(axis=2),
        "mean_eta": etas.mean(axis=2),
        "mean_signal": signals.mean(axis=2),
        "gate_fraction": active.mean(axis=2),
        "pre_gate_fraction": active[:, :, :min(60, horizon)].mean(axis=2),
        "post_gate_fraction": active[:, :, min(60, horizon):].mean(axis=2),
        "any_gate_pre": active[:, :, :min(60, horizon)].any(axis=2),
        "any_gate_post": active[:, :, min(60, horizon):].any(axis=2),
        "first_post_gate": np.full((k, episodes), np.nan),
        "eta_trajectory": etas,
        "signal_trajectory": signals,
        "trigger_trajectory": active,
        "prediction_trajectory": predictions,
    }
    for j in range(k):
        for i in range(episodes):
            idx = np.flatnonzero(active[j, i, min(60, horizon):])
            if idx.size:
                out["first_post_gate"][j, i] = float(idx[0])
    for label, (start, end) in WINDOWS.items():
        out[f"{label}_pass"] = passed[:, :, start:end].mean(axis=2)
        out[f"{label}_accuracy"] = correct[:, :, start:end].mean(axis=2)
    return out


def config_for_stage(method: str, cfg: sim.Config, scenario: dict,
                     config: dict, world: tuple, rates: np.ndarray) -> dict[str, np.ndarray]:
    return run_signal(cfg, scenario, method, [config], world, rates)


def array_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    return float(values[finite].mean()) if finite.any() else math.nan


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_20261129_round9_signal")
    parser.add_argument("--pilot-episodes", type=int, default=512)
    parser.add_argument("--calibration-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--evaluation-episodes", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.pilot_episodes, args.calibration_episodes, args.dev_episodes,
           args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("episode counts must be >=2 and bootstrap >=100")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {args.out}")
    if json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))["state"] != "complete":
        raise ValueError("Round 8 source run is incomplete")
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    for path in (Path(r8.__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.comp.__file__)):
        expected_hash = source_meta["code_sha256"].get(path.name)
        if expected_hash is None or r1.file_hash(path) != expected_hash:
            raise ValueError(f"source code changed since Round 8: {path.name}")
    historical = sim.load_historical_proxy()
    if historical["sha256"] != source_meta["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy source changed since Round 8")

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
    grids = {method: grid(method) for method in TUNED_METHODS}
    pilot_rows: list[dict] = []
    scores = {method: np.zeros(len(configs), dtype=np.float64)
              for method, configs in grids.items()}

    # The frozen Round 8 configuration is also run on each pilot world to keep
    # one common reference in diagnostics; it is not selected again.
    anchor_config = {"eta0": ETA0, "kappa": GATE_GAIN,
                     "tau": 0.1, "temperature": TEMPERATURE}
    for sid, scenario in scenarios.items():
        cfg = cfgs["pilot"]
        world = r1.make_data(cfg, scenario, world_seeds["pilot"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        anchor = config_for_stage("r8_anchor", cfg, scenario, anchor_config, world, rates)
        pilot_rows.append({
            "scenario": sid, "method": "r8_anchor", "config_index": 0,
            "parameters": json.dumps(anchor_config, sort_keys=True),
            "macro_score_component": float(anchor["all_pass"][0].mean() / len(scenarios)),
            "all_pass": float(anchor["all_pass"][0].mean()),
            "gate_fraction": float(anchor["gate_fraction"][0].mean()),
            "episodes": cfg.episodes, "world_seed": world_seeds["pilot"][sid],
        })
        for method, configs in grids.items():
            result = run_signal(cfg, scenario, method, configs, world, rates)
            means = result["all_pass"].mean(axis=1)
            scores[method] += means / len(scenarios)
            for ci, conf in enumerate(configs):
                pilot_rows.append({
                    "scenario": sid, "method": method, "config_index": ci,
                    "parameters": json.dumps(conf, sort_keys=True),
                    "macro_score_component": float(means[ci] / len(scenarios)),
                    "all_pass": float(means[ci]),
                    "gate_fraction": float(result["gate_fraction"][ci].mean()),
                    "episodes": cfg.episodes, "world_seed": world_seeds["pilot"][sid],
                })
        print(f"pilot {sid}", flush=True)
    write_csv(args.out / "pilot_config_results.csv", pilot_rows)

    selected = {
        method: {
            "index": int(np.argmax(scores[method])),
            "parameters": grids[method][int(np.argmax(scores[method]))],
            "pilot_macro_pass": float(np.max(scores[method])),
            "grid_size": len(grids[method]),
        }
        for method in TUNED_METHODS
    }
    selected["r8_anchor"] = {
        "index": 0, "parameters": anchor_config,
        "source": "frozen Round 8 selected configuration; not retuned in Round 9",
    }
    r1.write_json(args.out / "selected_parameters.json", selected)

    # Calibrate one global mean-rate-matched fixed control per dynamic method
    # on stage-separated worlds, retaining each method's action temperature.
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "calibration"})
    calibration_rows: list[dict] = []
    rates_by_method: dict[str, dict[str, float]] = {m: {} for m in ALL_DYNAMIC}
    for sid, scenario in scenarios.items():
        cfg = cfgs["calibration"]
        world = r1.make_data(cfg, scenario, world_seeds["calibration"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        configs_for_calibration = {
            "r8_anchor": anchor_config,
            **{m: selected[m]["parameters"] for m in TUNED_METHODS},
        }
        for method, conf in configs_for_calibration.items():
            result = config_for_stage(method, cfg, scenario, conf, world, rates)
            mean_eta = array_mean(result["mean_eta"][0])
            rates_by_method[method][sid] = mean_eta
            calibration_rows.append({
                "method": method, "scenario": sid, "mean_eta": mean_eta,
                "gate_fraction": array_mean(result["gate_fraction"][0]),
                "world_seed": world_seeds["calibration"][sid],
                "episodes": cfg.episodes,
            })
        print(f"calibration {sid}", flush=True)
    write_csv(args.out / "calibration_rate.csv", calibration_rows)
    matched_eta = {m: float(np.mean(list(by_scene.values())))
                   for m, by_scene in rates_by_method.items()}
    r1.write_json(args.out / "selected_parameters.json", {
        **selected,
        **{f"matched_fixed_for_{m}": {
            "parameters": {"eta": matched_eta[m], "temperature": TEMPERATURE},
            "source": "independent calibration, equal-weight mean across eight fixed conditions",
        } for m in ALL_DYNAMIC},
    })

    summaries = tuple(f"{w}_{metric}" for w in WINDOWS for metric in ("pass", "accuracy"))
    summary_metrics = (*summaries, "brier", "mean_eta", "mean_signal", "gate_fraction",
                       "pre_gate_fraction", "post_gate_fraction", "any_gate_pre",
                       "any_gate_post", "first_post_gate")
    comparisons = []
    for method in ALL_DYNAMIC:
        baselines = [f"matched_fixed_for_{method}"]
        if method != "r8_anchor":
            baselines.append("r8_anchor")
        comparisons.extend((method, baseline) for baseline in baselines)
    for stage in ("dev", "evaluation"):
        cfg = cfgs[stage]
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        metrics_rows: list[dict] = []
        pair_rows: list[dict] = []
        macro_rows: list[dict] = []
        step_rows: list[dict] = []
        factorial_rows: list[dict] = []
        episode_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        episode_path = args.out / f"{stage}_episode_metrics.csv"
        fieldnames = ["scenario", "method", "episode", *summary_metrics]
        with episode_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for sid, scenario in scenarios.items():
                world = r1.make_data(cfg, scenario, world_seeds[stage][sid])
                rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
                methods_to_run = {
                    "r8_anchor": ("r8_anchor", anchor_config),
                    **{m: (m, selected[m]["parameters"]) for m in TUNED_METHODS},
                }
                results: dict[str, dict[str, np.ndarray]] = {}
                for method, (impl, conf) in methods_to_run.items():
                    results[method] = config_for_stage(impl, cfg, scenario, conf, world, rates)
                    fixed_name = f"matched_fixed_for_{method}"
                    results[fixed_name] = config_for_stage(
                        "fixed", cfg, scenario,
                        {"eta": matched_eta[method]}, world, rates,
                    )
                episode_results[sid] = results
                for method, res in results.items():
                    row_means = {}
                    for key in summary_metrics:
                        arr = res[key][0]
                        row_means[key] = array_mean(arr)
                    metrics_rows.append({
                        "scenario": sid, "method": method,
                        "all_pass": array_mean(res["all_pass"][0]),
                        "all_accuracy": array_mean(res["all_accuracy"][0]),
                        "brier": array_mean(res["brier"][0]),
                        "mean_eta": row_means["mean_eta"],
                        "gate_fraction": row_means["gate_fraction"],
                        "post_gate_fraction": row_means["post_gate_fraction"],
                        "episodes": cfg.episodes,
                        "world_seed": world_seeds[stage][sid],
                    })
                    if stage in ("dev", "evaluation"):
                        for t in range(cfg.horizon):
                            step_rows.append({
                                "scenario": sid, "method": method, "t": t,
                                "mean_pass": float(res["passed"][0, :, t].mean()),
                                "mean_accuracy": float(res["correct"][0, :, t].mean()),
                                "mean_eta": float(res["eta_trajectory"][0, :, t].mean()),
                                "mean_signal": float(res["signal_trajectory"][0, :, t].mean()),
                                "trigger_rate": float(res["trigger_trajectory"][0, :, t].mean()),
                                "mean_prediction": float(res["prediction_trajectory"][0, :, t].mean()),
                                "episodes": cfg.episodes,
                            })
                    for i in range(cfg.episodes):
                        writer.writerow({
                            "scenario": sid, "method": method, "episode": i,
                            **{key: float(res[key][0, i])
                               if np.isfinite(res[key][0, i]) else ""
                               for key in summary_metrics},
                        })
                print(f"{stage} {sid}", flush=True)

        pair_diffs: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
        for sid, results in episode_results.items():
            for candidate, baseline in comparisons:
                for metric in ("all_pass", "all_accuracy"):
                    diff = results[candidate][metric][0] - results[baseline][metric][0]
                    pair_diffs.setdefault((candidate, baseline, metric), {})[sid] = diff
                    mean, lo, hi = r8.paired_ci(diff, STAGE_SEEDS[stage] + len(pair_diffs), args.bootstrap)
                    pair_rows.append({
                        "candidate": candidate, "baseline": baseline, "scenario": sid,
                        "metric": metric, "difference": mean, "ci95_low": lo,
                        "ci95_high": hi, "episodes": cfg.episodes,
                        "independent_unit": "paired episode",
                    })
        for (candidate, baseline, metric), by_scene in pair_diffs.items():
            mean, lo, hi = r8.macro_ci(
                by_scene, STAGE_SEEDS[stage] + len(macro_rows) + 900000, args.bootstrap
            )
            macro_rows.append({
                "candidate": candidate, "baseline": baseline, "metric": metric,
                "difference": mean, "ci95_low": lo, "ci95_high": hi,
                "base_scenarios": 4, "modes_per_base": 2,
                "episodes_per_condition": cfg.episodes,
                "bootstrap_reps": args.bootstrap,
                "independent_unit": "paired episode within each fixed base world",
            })
        for metric in ("all_pass", "all_accuracy"):
            d = {
                method: pair_diffs[(method, f"matched_fixed_for_{method}", metric)]
                for method in TUNED_METHODS
            }
            contrasts = {
                "accumulator_main_effect": {
                    sid: ((d["fast_cusum"][sid] - d["fast_ewma"][sid])
                          + (d["slow_cusum"][sid] - d["slow_ewma"][sid])) / 2.0
                    for sid in scenarios
                },
                "reference_main_effect": {
                    sid: ((d["slow_ewma"][sid] - d["fast_ewma"][sid])
                          + (d["slow_cusum"][sid] - d["fast_cusum"][sid])) / 2.0
                    for sid in scenarios
                },
                "reference_by_accumulator_interaction": {
                    sid: ((d["slow_cusum"][sid] - d["slow_ewma"][sid])
                          - (d["fast_cusum"][sid] - d["fast_ewma"][sid]))
                    for sid in scenarios
                },
            }
            for contrast_name, by_scene in contrasts.items():
                mean, lo, hi = r8.macro_ci(
                    by_scene, STAGE_SEEDS[stage] + len(factorial_rows) + 800000,
                    args.bootstrap,
                )
                factorial_rows.append({
                    "contrast": contrast_name, "metric": metric,
                    "difference": mean, "ci95_low": lo, "ci95_high": hi,
                    "base_scenarios": 4, "modes_per_base": 2,
                    "episodes_per_condition": cfg.episodes,
                    "bootstrap_reps": args.bootstrap,
                    "independent_unit": "paired episode within each fixed base world",
                })
        write_csv(args.out / f"{stage}_metrics.csv", metrics_rows)
        write_csv(args.out / f"{stage}_pairs.csv", pair_rows)
        write_csv(args.out / f"{stage}_macro_pairs.csv", macro_rows)
        write_csv(args.out / f"{stage}_step_metrics.csv", step_rows)
        write_csv(args.out / f"{stage}_factorial_contrasts.csv", factorial_rows)

    metadata = {
        "round": 9,
        "title": "Controlled ablation of reference timescale and residual evidence accumulator",
        "hypothesis": "The Round 8 fixed-threshold EWMA gate activates on stationary residual noise because its threshold is not variance-calibrated; slower references and cumulative two-sided evidence may improve selectivity.",
        "methods": {
            "frozen_anchor": "Round 8 selected gate: shared P reference, raw signed residual EWMA, tau=.1.",
            "fast_ewma": "fast/shared P reference, variance-standardized Bernoulli residual, EWMA.",
            "fast_cusum": "fast/shared P reference, variance-standardized residual, two-sided Page CUSUM.",
            "slow_ewma": "separate slow R reference, standardized residual, EWMA.",
            "slow_cusum": "separate slow R reference, standardized residual, two-sided Page CUSUM.",
        },
        "fixed_parameters": {
            "eta0": ETA0, "gate_gain": GATE_GAIN, "temperature": TEMPERATURE,
            "ewma_alpha": EWMA_ALPHA, "slow_reference_grid": [0.02, 0.05, 0.1],
            "probability_clip": list(P_CLIP),
        },
        "grids": grids,
        "selected": selected,
        "matched_eta": matched_eta,
        "stage_configs": {s: asdict(cfg) for s, cfg in cfgs.items()},
        "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": world_seeds,
        "scenarios": scenarios,
        "historical_proxy": historical,
        "round8_source_metadata_sha256": r1.file_hash(SOURCE / "metadata.json"),
        "code_sha256": {
            p.name: r1.file_hash(p)
            for p in (Path(__file__), Path(sim.__file__), Path(r1.__file__), Path(r8.__file__))
        },
        "independent_unit": "episode; macro bootstrap jointly resamples paired episodes across two outcome modes within each fixed base world",
        "selection": "one configuration per signal family selected by pilot macro pass rate; fixed controls calibrated on independent calibration episodes; dev and evaluation worlds are disjoint from pilot and calibration",
        "brier_definition": "mean_t (b_t - predicted_pass_probability_t)^2, first per episode then equally averaged; predictor is the method reference memory before observing feedback",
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
                      "selected": selected, "matched_eta": matched_eta},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
