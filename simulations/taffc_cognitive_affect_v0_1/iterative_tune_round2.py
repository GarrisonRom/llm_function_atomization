#!/usr/bin/env python3
"""Feedback-driven second round with matched-temperature and memory controls.

See ITERATIVE_TUNING_DESIGN.md section 5 for equations and pseudocode.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import compare_literature as comp
import iterative_tune_round1 as r1
import simulate as sim


TUNED = ("ema_only", "immediate_q", "hybrid_fixed", "shuffled_history",
         "adaptive_temperature", "ucb1", "ema_ucb")
METHODS = (*TUNED, "matched_temperature")


def param_grid(method: str) -> list[dict]:
    if method in ("ema_only", "immediate_q"):
        return [{"temperature": float(t)} for t in np.geomspace(.003125, .4, 24)]
    if method in ("hybrid_fixed", "shuffled_history"):
        return [{"weight": w, "temperature": t}
                for w in (.5, 1., 2., 4., 8., 16.) for t in (.003125, .00625, .0125, .025)]
    if method == "adaptive_temperature":
        return [{"weight": w, "temperature": t, "kappa": k}
                for w in (1., 2.) for t in (.003125, .00625, .0125) for k in (-2., -1., 1., 2.)]
    if method in ("ucb1", "ema_ucb"):
        return r1.param_grid("ucb1")
    raise ValueError(method)


def validate(method: str, configs: list[dict]) -> None:
    if method not in METHODS or not configs:
        raise ValueError("unknown method or empty configs")
    for p in configs:
        if "temperature" in p and (not np.isfinite(p["temperature"]) or p["temperature"] <= 0):
            raise ValueError("temperature must be positive and finite")
        for key in ("coefficient", "weight"):
            if key in p and (not np.isfinite(p[key]) or p[key] < 0):
                raise ValueError(f"{key} must be nonnegative and finite")
        if "kappa" in p and not np.isfinite(p["kappa"]):
            raise ValueError("kappa must be finite")


def run(cfg: sim.Config, scenario: dict, method: str, configs: list[dict], world: tuple,
        rates: np.ndarray, keep_actions: bool = False, keep_trace: bool = False) -> dict:
    validate(method, configs)
    if cfg.episodes < 2 or cfg.horizon < 16:
        raise ValueError("episodes must be >=2 and horizon >=16")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must be four probabilities")
    goals, obs, ue, ua, uo = world
    k, e, h = len(configs), cfg.episodes, cfg.horizon
    if goals.shape != (e, h + 1) or obs.shape != (e, h + 1) or any(x.shape != (e, h) for x in (ue, ua, uo)):
        raise ValueError("world shape mismatch")
    n = k * e
    rows = np.arange(n)
    episode = np.tile(np.arange(e), k)
    pidx = np.repeat(np.arange(k), e)
    vectors = {key: np.array([p.get(key, 0.0) for p in configs], dtype=float)[pidx]
               for key in {key for p in configs for key in p}}
    q = np.zeros((n, 4, 4))
    p = np.zeros((n, 4, 4))
    transition = np.zeros((n, 4, 4, 4), dtype=np.int32)
    visits = np.zeros((n, 4, 4), dtype=np.int32)
    successes = np.zeros((n, 4, 4), dtype=np.int32)
    v, u = np.zeros(n), np.zeros(n)
    pass_sum, acc_sum, post_sum, temp_sum = (np.zeros(n) for _ in range(4))
    actions = np.empty((n, h), dtype=np.int8) if keep_actions else None
    trace = []
    for t in range(h):
        s, target = obs[episode, t], goals[episode, t]
        qstate, pstate = q[rows, s], p[rows, s]
        temp = np.full(n, np.nan)
        if method in ("ucb1", "ema_ucb"):
            counts, wins = visits[rows, s], successes[rows, s]
            unseen = counts == 0
            has_unseen = unseen.any(axis=1)
            total = np.maximum(counts.sum(axis=1), 1)
            estimate = wins / np.maximum(counts, 1) if method == "ucb1" else (pstate + 1) / 2
            score = estimate + vectors["coefficient"][:, None] * np.sqrt(
                np.log(total[:, None]) / np.maximum(counts, 1))
            score = np.where(has_unseen[:, None], np.where(unseen, 1.0, 0.0), score)
            action = comp.uniform_tie_choice(score, ua[episode, t])
        else:
            if method == "ema_only":
                score = pstate
            elif method == "immediate_q":
                score = qstate
            elif method == "shuffled_history":
                score = qstate + vectors["weight"][:, None] * np.roll(pstate, -1, axis=1)
            else:
                score = qstate + vectors["weight"][:, None] * pstate
            if method == "adaptive_temperature":
                temp = np.clip(vectors["temperature"] * np.exp(vectors["kappa"] * u), .001, 1.0)
            else:
                temp = vectors["temperature"]
            action = comp.categorical_softmax(score / temp[:, None], ua[episode, t], 1.0)
            temp_sum += temp
        right = action == target
        passed = right & (uo[episode, t] < rates[target])
        reward = np.where(passed, 1., -.25)
        nxt = obs[episode, t + 1]
        old_q, old_p, old_u = q[rows, s, action].copy(), p[rows, s, action].copy(), u.copy()
        vnext = q[rows, nxt].max(axis=1) if t + 1 < h and method != "immediate_q" else np.zeros(n)
        delta = cfg.alpha * (reward + cfg.gamma * vnext - old_q)
        counts = transition[rows, s, action]
        surprise = 1.0 - (transition[rows, s, action, nxt] + 1.0) / (counts.sum(axis=1) + 4.0)
        relevance = np.minimum(1.0, np.abs(delta) / 0.2)
        q[rows, s, action] += delta
        p[rows, s, action] = 0.8 * old_p + 0.2 * (2.0 * passed - 1.0)
        v = 0.8 * v + 0.2 * np.clip(delta, -1.0, 1.0)
        u = 0.8 * u + 0.2 * surprise * relevance
        transition[rows, s, action, nxt] += 1
        visits[rows, s, action] += 1
        successes[rows, s, action] += passed
        pass_sum += passed
        acc_sum += right
        if t >= h // 2:
            post_sum += right
        if actions is not None:
            actions[:, t] = action
        if keep_trace:
            if k != 1:
                raise ValueError("trace requires one selected config")
            trace.append({"t": t, "target": sim.OPERATIONS[int(target[0])],
                          "observation": sim.OPERATIONS[int(s[0])], "action": sim.OPERATIONS[int(action[0])],
                          "correct": int(right[0]), "simulated_pass": int(passed[0]), "reward": float(reward[0]),
                          "q_selected_before": float(old_q[0]), "feedback_memory_before": float(old_p[0]),
                          "arousal_before": float(old_u[0]), "td_delta": float(delta[0]),
                          "surprise": float(surprise[0]), "relevance": float(relevance[0]),
                          "temperature": float(temp[0]), "arousal_after": float(u[0]),
                          "action_scores": json.dumps([float(x) for x in score[0]])})
    shape = lambda x: x.reshape(k, e)
    result = {"proxy_pass_rate": shape(pass_sum / h), "accuracy": shape(acc_sum / h),
              "mean_reward": shape(1.25 * pass_sum / h - .25),
              "post_shift_accuracy": shape(post_sum / (h - h // 2)) if scenario["drift"] else np.full((k, e), np.nan),
              "mean_temperature": shape(temp_sum / h) if method not in ("ucb1", "ema_ucb") else np.full((k, e), np.nan),
              "final_valence": shape(v), "final_arousal": shape(u), "trace": trace}
    if actions is not None:
        result["actions"] = actions.reshape(k, e, h)
    return result


def invariants() -> dict:
    cfg = sim.Config(episodes=24, horizon=24)
    scene = sim.BASE_SCENARIOS["mid_episode_mapping_shift"]
    world, rates = r1.make_data(cfg, scene, 719), np.ones(4)
    p = {"temperature": .0125, "weight": 2.0}
    hybrid = run(cfg, scene, "hybrid_fixed", [p], world, rates, True)
    old = r1.run_method(cfg, scene, "valence_only", [p], world, rates, True)
    if not np.array_equal(hybrid["actions"], old["actions"]):
        raise AssertionError("hybrid must match previous valence-only model")
    adaptive = run(cfg, scene, "adaptive_temperature", [{**p, "kappa": 0.}], world, rates, True)
    matched = run(cfg, scene, "matched_temperature", [p], world, rates, True)
    if not np.array_equal(hybrid["actions"], adaptive["actions"]) or not np.array_equal(hybrid["actions"], matched["actions"]):
        raise AssertionError("zero kappa and matched temperature must reduce to hybrid")
    shuffle_zero = run(cfg, scene, "shuffled_history", [{"temperature": .05, "weight": 0.}], world, rates, True)
    qsoft = r1.run_method(cfg, scene, "q_softmax", [{"temperature": .05}], world, rates, True)
    if not np.array_equal(shuffle_zero["actions"], qsoft["actions"]):
        raise AssertionError("zero shuffled weight must reduce to Q softmax")
    for method, p0 in (("ema_only", {"temperature": 0.}), ("hybrid_fixed", {"temperature": .1, "weight": -1.})):
        try:
            validate(method, [p0])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid config accepted")
    return {"hybrid_matches_prior_valence_only": True, "kappa_zero_matches_hybrid": True,
            "matched_matches_hybrid": True, "zero_shuffled_matches_q": True,
            "invalid_config_rejected": True, "episodes": cfg.episodes, "horizon": cfg.horizon, "seed": 719}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-episodes", type=int, default=512)
    ap.add_argument("--calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--pilot-seed", type=int, default=2026112703)
    ap.add_argument("--calibration-seed", type=int, default=2026112704)
    ap.add_argument("--dev-seed", type=int, default=2026112705)
    ap.add_argument("--evaluation-seed", type=int, default=2026112706)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_round2")
    args = ap.parse_args()
    counts = (args.pilot_episodes, args.calibration_episodes, args.dev_episodes, args.evaluation_episodes)
    seed_values = (args.pilot_seed, args.calibration_seed, args.dev_seed, args.evaluation_seed)
    if min(counts) < 2 or args.horizon < 16 or args.bootstrap < 100:
        raise ValueError("need >=2 episodes, horizon>=16 and bootstrap>=100")
    if min(seed_values) < 0 or len(set(seed_values)) != 4:
        raise ValueError("stage seeds must be distinct and nonnegative")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    r1.write_json(args.out / "status.json", {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    checked = invariants()
    print("invariants passed", flush=True)
    grids = {m: param_grid(m) for m in TUNED}
    if any(len(v) != 24 for v in grids.values()):
        raise AssertionError("seven tuned methods require 24 parameter configurations each")
    historical = sim.load_historical_proxy()
    proxy = np.array([historical["counts"][name]["rate"] for name in sim.OPERATIONS])
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode} for name, s in sim.BASE_SCENARIOS.items()
                 for mode in ("ideal_correct", "historical_sft_proxy")}
    configs = {stage: sim.Config(episodes=n, horizon=args.horizon, seed=seed, bootstrap=args.bootstrap)
               for stage, n, seed in zip(("pilot", "calibration", "dev", "evaluation"), counts, seed_values)}
    world_seeds = {stage: {name: r1.world_seed(cfg.seed, name.split("__", 1)[0]) for name in scenarios}
                   for stage, cfg in configs.items()}
    for i, x in enumerate(world_seeds):
        for y in list(world_seeds)[i + 1:]:
            if set(world_seeds[x].values()) & set(world_seeds[y].values()):
                raise ValueError(f"{x} and {y} world seeds overlap")
    scores = {method: np.zeros(24) for method in TUNED}
    pilot = []
    for scenario_id, scenario in scenarios.items():
        cfg = configs["pilot"]
        world = r1.make_data(cfg, scenario, world_seeds["pilot"][scenario_id])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        for method in TUNED:
            result = run(cfg, scenario, method, grids[method], world, rates)
            vals = result["proxy_pass_rate"].mean(axis=1)
            scores[method] += vals / len(scenarios)
            for idx, value in enumerate(vals):
                pilot.append({"scenario": scenario_id, "method": method, "config_index": idx,
                              "config_json": json.dumps(grids[method][idx], sort_keys=True),
                              "pilot_proxy_pass_rate": float(value), "episodes": cfg.episodes,
                              "world_seed": world_seeds["pilot"][scenario_id]})
        print(f"pilot completed {scenario_id}", flush=True)
        sim.write_rows(args.out / "pilot_config_results_partial.csv", pilot)
    selected = {m: {"config_index": int(np.argmax(scores[m])), "parameters": grids[m][int(np.argmax(scores[m]))],
                    "pilot_macro_proxy_pass_rate": float(np.max(scores[m]))} for m in TUNED}
    sim.write_rows(args.out / "pilot_config_results.csv", pilot)
    r1.write_json(args.out / "status.json", {"state": "running_calibration", "pilot_complete": True})
    calibration = []
    for scenario_id, scenario in scenarios.items():
        cfg = configs["calibration"]
        world = r1.make_data(cfg, scenario, world_seeds["calibration"][scenario_id])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = run(cfg, scenario, "adaptive_temperature", [selected["adaptive_temperature"]["parameters"]], world, rates)
        calibration.append({"scenario": scenario_id, "mean_temperature": float(result["mean_temperature"].mean()),
                            "episodes": cfg.episodes, "world_seed": world_seeds["calibration"][scenario_id]})
    matched_temp = float(np.mean([r["mean_temperature"] for r in calibration]))
    selected["matched_temperature"] = {"parameters": {"temperature": matched_temp,
                                          "weight": selected["adaptive_temperature"]["parameters"]["weight"]},
                                       "source": "independent calibration mean temperature across eight scenarios"}
    r1.write_json(args.out / "selected_parameters.json", selected)
    sim.write_rows(args.out / "calibration_temperature.csv", calibration)
    r1.write_json(args.out / "status.json", {"state": "running_dev", "calibration_complete": True})
    metrics = ("proxy_pass_rate", "accuracy", "mean_reward", "post_shift_accuracy", "mean_temperature",
               "final_valence", "final_arousal")
    for stage in ("dev", "evaluation"):
        metric_rows, pair_rows, episode_rows, traces = [], [], [], []
        cfg = configs[stage]
        for scenario_id, scenario in scenarios.items():
            world = r1.make_data(cfg, scenario, world_seeds[stage][scenario_id])
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            results = {}
            for method in METHODS:
                result = run(cfg, scenario, method, [selected[method]["parameters"]], world, rates, keep_trace=True)
                results[method] = result
                traces.extend({"scenario": scenario_id, "method": method, "episode": 0, **item} for item in result["trace"])
                for metric in metrics:
                    vals = result[metric][0]
                    valid = vals[np.isfinite(vals)]
                    metric_rows.append({"scenario": scenario_id, "method": method, "metric": metric,
                                        "mean": float(valid.mean()) if valid.size else math.nan,
                                        "valid_episodes": int(valid.size), "total_episodes": cfg.episodes})
                for i in range(cfg.episodes):
                    episode_rows.append({"scenario": scenario_id, "method": method, "episode": i,
                                         **{metric: float(result[metric][0, i]) for metric in metrics}})
            for candidate in ("adaptive_temperature", "hybrid_fixed"):
                for baseline in (m for m in METHODS if m != candidate):
                    for metric in ("proxy_pass_rate", "accuracy", "post_shift_accuracy"):
                        diff = results[candidate][metric][0] - results[baseline][metric][0]
                        valid = diff[np.isfinite(diff)]
                        rng = np.random.default_rng(world_seeds[stage][scenario_id] + 500 + len(metric))
                        lo, hi = sim.percentile_ci(valid, rng, args.bootstrap)
                        pair_rows.append({"scenario": scenario_id, "candidate": candidate, "baseline": baseline,
                                          "metric": metric, "mean_difference": float(valid.mean()) if valid.size else math.nan,
                                          "ci95_low": lo, "ci95_high": hi, "valid_episodes": len(valid)})
            print(f"{stage} completed {scenario_id}", flush=True)
        sim.write_rows(args.out / f"{stage}_metrics.csv", metric_rows)
        sim.write_rows(args.out / f"{stage}_pairs.csv", pair_rows)
        sim.write_rows(args.out / f"{stage}_episode_metrics.csv", episode_rows)
        sim.write_rows(args.out / f"{stage}_sample_traces.csv", traces)
        r1.write_json(args.out / "status.json", {"state": f"{stage}_complete"})
    metadata = {"tuned_methods": TUNED, "all_methods": METHODS, "parameter_grids": grids, "selected": selected,
                "stage_configs": {s: asdict(c) for s, c in configs.items()}, "scenarios": scenarios,
                "world_seeds": world_seeds, "historical_proxy": historical, "invariants": checked,
                "code_sha256": {p.name: r1.file_hash(p) for p in (Path(__file__), Path(r1.__file__),
                                Path(sim.__file__), Path(comp.__file__))}, "numpy": np.__version__,
                "python": sys.version, "platform": platform.platform(),
                "pilot_selection": "24 configs per tuned method, eight-scenario equal mean, first tie wins",
                "calibration": "independent worlds, freeze adaptive model; match eight-scenario mean temperature",
                "evaluation": "new random trajectories in same 8 predefined scenario generators, not new tasks",
                "bootstrap": "paired episodes, percentile bootstrap within each scenario, 2000 samples"}
    r1.write_json(args.out / "metadata.json", metadata)
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat(),
                                            "pilot_rows": len(pilot)})
    print(json.dumps({"state": "complete", "out": str(args.out), "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
