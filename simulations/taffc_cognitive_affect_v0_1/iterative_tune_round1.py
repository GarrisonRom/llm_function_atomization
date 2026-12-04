#!/usr/bin/env python3
"""Paired, equal-grid-budget pilot and fresh-development comparison.

Exact mathematical contract and pseudocode: ITERATIVE_TUNING_DESIGN.md.
No project data is transmitted. Prior outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import compare_literature as comparison
import simulate as sim
import temperature_sensitivity as previous


METHODS = ("fixed_epsilon", "global_epsilon", "q_softmax", "local_gate",
           "valence_only", "global_gate", "ucb1")
EPS_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.09, 0.10, 0.11, 0.12,
            0.13, 0.14, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30, 0.35, 0.40,
            0.45, 0.50, 0.575, 0.65)
TEMPS = (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4)
WEIGHTS = (0.25, 0.5, 1.0, 2.0)
EPS_BASE = (0.02, 0.05, 0.1, 0.12, 0.2, 0.35)
COEFF = ((0.0, 0.0), (0.8, 0.0), (0.0, 0.2), (0.8, 0.2))


def param_grid(method: str) -> list[dict]:
    if method == "fixed_epsilon":
        return [{"epsilon": v} for v in EPS_GRID]
    if method == "global_epsilon":
        return [{"epsilon0": e, "beta": b, "gamma": c} for e in EPS_BASE for b, c in COEFF]
    if method == "q_softmax":
        return [{"temperature": float(t)} for t in np.geomspace(0.0125, 0.64, 24)]
    if method in ("local_gate", "valence_only", "global_gate"):
        return [{"temperature": t, "weight": w} for t in TEMPS for w in WEIGHTS]
    if method == "ucb1":
        vals = sorted([float(v) for v in np.geomspace(0.05, 4.0, 23)] + [math.sqrt(2.0)])
        return [{"coefficient": v} for v in vals]
    raise ValueError(f"unknown method {method}")


def check_params(method: str, params: list[dict]) -> None:
    if method not in METHODS or not params:
        raise ValueError("unknown method or empty parameter list")
    for p in params:
        if "temperature" in p and (not np.isfinite(p["temperature"]) or p["temperature"] <= 0):
            raise ValueError("temperature must be positive and finite")
        for key in ("weight", "coefficient", "beta", "gamma"):
            if key in p and (not np.isfinite(p[key]) or p[key] < 0):
                raise ValueError(f"{key} must be nonnegative and finite")
        for key in ("epsilon", "epsilon0"):
            if key in p and (not np.isfinite(p[key]) or not 0.02 <= p[key] <= 0.65):
                raise ValueError(f"{key} must be in [0.02,0.65]")


def make_data(cfg: sim.Config, scenario: dict, seed: int):
    rng = np.random.default_rng(seed)
    goals, obs = sim.make_world(cfg, scenario, rng)
    ue, ua, uo = (rng.random((cfg.episodes, cfg.horizon)) for _ in range(3))
    return goals, obs, ue, ua, uo


def run_method(cfg: sim.Config, scenario: dict, method: str, params: list[dict],
               world: tuple, rates: np.ndarray, keep_actions: bool = False,
               keep_trace: bool = False) -> dict:
    """Evaluate all configurations on the same episode/random streams in parallel."""
    check_params(method, params)
    if cfg.episodes < 2 or cfg.horizon < 16:
        raise ValueError("episodes must be >=2 and horizon must be >=16")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must be four finite probabilities")
    g, o, ue, ua, uo = world
    k, e, h = len(params), cfg.episodes, cfg.horizon
    for arr in (g, o):
        if arr.shape != (e, h + 1):
            raise ValueError("invalid goal/observation shape")
    for arr in (ue, ua, uo):
        if arr.shape != (e, h):
            raise ValueError("invalid random-uniform shape")
    n = k * e
    row = np.arange(n)
    episode = np.tile(np.arange(e), k)
    pidx = np.repeat(np.arange(k), e)
    q = np.zeros((n, 4, 4))
    p = np.zeros((n, 4, 4))
    a = np.zeros((n, 4, 4))
    transitions = np.zeros((n, 4, 4, 4), dtype=np.int32)
    visits = np.zeros((n, 4, 4), dtype=np.int32)
    successes = np.zeros((n, 4, 4), dtype=np.int32)
    v, u = np.zeros(n), np.zeros(n)
    pass_sum, acc_sum, post_sum, eps_sum = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    actions = np.empty((n, h), dtype=np.int8) if keep_actions else None
    trace = []
    param_vectors = {key: np.array([p0.get(key, 0.0) for p0 in params], dtype=float)[pidx]
                     for key in {key for p0 in params for key in p0}}
    for t in range(h):
        state = o[episode, t]
        target = g[episode, t]
        qstate = q[row, state]
        explore_uniform, action_uniform = ue[episode, t], ua[episode, t]
        epsilon = np.full(n, np.nan)
        if method in ("fixed_epsilon", "global_epsilon"):
            if method == "fixed_epsilon":
                epsilon = param_vectors["epsilon"]
            else:
                epsilon = np.clip(param_vectors["epsilon0"] + param_vectors["beta"] * np.maximum(0, -v)
                                  + param_vectors["gamma"] * u, 0.02, 0.65)
            action = sim.choose_q_action(q, state, epsilon, explore_uniform, action_uniform)
            score = qstate
            eps_sum += epsilon
        elif method in ("q_softmax", "local_gate", "valence_only", "global_gate"):
            score = qstate.copy()
            if method == "local_gate":
                score += param_vectors["weight"][:, None] * p[row, state] * a[row, state]
            elif method == "valence_only":
                score += param_vectors["weight"][:, None] * p[row, state]
            elif method == "global_gate":
                score += param_vectors["weight"][:, None] * p[row, state] * u[:, None]
            # Temperature may differ across configurations, but categorical_softmax's
            # row-wise implementation expects a scalar; divide here then pass T=1.
            action = comparison.categorical_softmax(score / param_vectors["temperature"][:, None], action_uniform, 1.0)
        else:
            count = visits[row, state]
            hit = successes[row, state]
            unseen = count == 0
            has_unseen = unseen.any(axis=1)
            total = np.maximum(count.sum(axis=1), 1)
            score = hit / np.maximum(count, 1) + param_vectors["coefficient"][:, None] * np.sqrt(
                np.log(total[:, None]) / np.maximum(count, 1))
            score = np.where(has_unseen[:, None], np.where(unseen, 1.0, 0.0), score)
            action = comparison.uniform_tie_choice(score, action_uniform)
        right = action == target
        passed = right & (uo[episode, t] < rates[target])
        reward = np.where(passed, 1.0, -0.25)
        nxt = o[episode, t + 1]
        vnext = q[row, nxt].max(axis=1) if t + 1 < h else np.zeros(n)
        delta = cfg.alpha * (reward + cfg.gamma * vnext - q[row, state, action])
        previous_q = q[row, state, action].copy()
        previous_v, previous_u = v.copy(), u.copy()
        previous_p = p[row, state, action].copy()
        previous_a = a[row, state, action].copy()
        counts = transitions[row, state, action]
        surprise = 1.0 - (transitions[row, state, action, nxt] + 1.0) / (counts.sum(axis=1) + 4.0)
        relevance = np.minimum(1.0, np.abs(delta) / 0.2)
        q[row, state, action] += delta
        p[row, state, action] = 0.8 * previous_p + 0.2 * (2.0 * passed - 1.0)
        a[row, state, action] = 0.8 * previous_a + 0.2 * relevance
        v = 0.8 * v + 0.2 * np.clip(delta, -1.0, 1.0)
        u = 0.8 * u + 0.2 * surprise * relevance
        transitions[row, state, action, nxt] += 1
        visits[row, state, action] += 1
        successes[row, state, action] += passed
        pass_sum += passed
        acc_sum += right
        if t >= h // 2:
            post_sum += right
        if actions is not None:
            actions[:, t] = action
        if keep_trace:
            if k != 1:
                raise ValueError("one selected parameter configuration required for trace")
            trace.append({"t": t, "true_operation": sim.OPERATIONS[int(target[0])],
                          "observed_operation": sim.OPERATIONS[int(state[0])],
                          "selected_operation": sim.OPERATIONS[int(action[0])],
                          "correct": int(right[0]), "simulated_pass": int(passed[0]),
                          "reward": float(reward[0]), "q_selected_before": float(previous_q[0]),
                          "td_delta": float(delta[0]), "valence_before": float(previous_v[0]),
                          "arousal_before": float(previous_u[0]), "local_pleasure_before": float(previous_p[0]),
                          "local_arousal_before": float(previous_a[0]), "surprise": float(surprise[0]),
                          "relevance": float(relevance[0]), "valence_after": float(v[0]),
                          "arousal_after": float(u[0]), "epsilon": float(epsilon[0]),
                          "action_scores": json.dumps([float(x) for x in score[0]])})
    shaped = lambda x: x.reshape(k, e)
    result = {"proxy_pass_rate": shaped(pass_sum / h), "accuracy": shaped(acc_sum / h),
              "mean_reward": shaped(1.25 * pass_sum / h - 0.25),
              "post_shift_accuracy": shaped(post_sum / (h - h // 2)) if scenario["drift"] else np.full((k, e), np.nan),
              "mean_epsilon": shaped(eps_sum / h) if method in ("fixed_epsilon", "global_epsilon") else np.full((k, e), np.nan),
              "final_valence": shaped(v), "final_arousal": shaped(u), "trace": trace}
    if actions is not None:
        result["actions"] = actions.reshape(k, e, h)
    return result


def check_invariants() -> dict:
    cfg = sim.Config(episodes=24, horizon=24)
    scene = sim.BASE_SCENARIOS["mid_episode_mapping_shift"]
    world = make_data(cfg, scene, 713)
    rates = np.ones(4)
    fixed = run_method(cfg, scene, "fixed_epsilon", [{"epsilon": 0.12}], world, rates, True)
    dyn = run_method(cfg, scene, "global_epsilon", [{"epsilon0": 0.12, "beta": 0.0, "gamma": 0.0}], world, rates, True)
    if not np.array_equal(fixed["actions"], dyn["actions"]):
        raise AssertionError("zero feedback must match fixed epsilon on every action")
    soft = run_method(cfg, scene, "q_softmax", [{"temperature": 0.05}], world, rates, True)
    gate = run_method(cfg, scene, "local_gate", [{"temperature": 0.05, "weight": 0.0}], world, rates, True)
    if not np.array_equal(soft["actions"], gate["actions"]):
        raise AssertionError("zero gate must match Q softmax on every action")
    ours = run_method(cfg, scene, "global_epsilon", [{"epsilon0": 0.12, "beta": 0.8, "gamma": 0.2}], world, rates, True)
    existing = sim.run_policy(cfg, scene, "coupled_appraisal", *world, rates, 0.12)
    if not np.array_equal(ours["actions"][0], existing["actions"]):
        raise AssertionError("original candidate must match existing simulator on every action")
    local = run_method(cfg, scene, "local_gate", [{"temperature": 0.8, "weight": 1.0}], world, rates, True)
    prev = previous.run_temp(cfg, scene, True, 0.4, world[0], world[1], world[3], world[4], rates)
    if not np.array_equal(local["actions"][0], prev["actions"]):
        raise AssertionError("local gate must match previous Kuremoto adaptation at equivalent scale")
    for method, pars in [("q_softmax", [{"temperature": 0.0}]), ("local_gate", [{"temperature": .1, "weight": -1.0}])]:
        try:
            check_params(method, pars)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid configuration was not rejected")
    return {"zero_feedback_equals_fixed": True, "zero_gate_equals_softmax": True,
            "original_candidate_equals_prior": True, "local_gate_equals_prior": True,
            "invalid_config_rejected": True, "episodes": cfg.episodes, "horizon": cfg.horizon,
            "world_seed": 713}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def world_seed(seed: int, base_name: str) -> int:
    return seed + int.from_bytes(hashlib.sha256(base_name.encode("utf-8")).digest()[:4], "big")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-episodes", type=int, default=512)
    parser.add_argument("--dev-episodes", type=int, default=2048)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--pilot-seed", type=int, default=2026112701)
    parser.add_argument("--dev-seed", type=int, default=2026112702)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_round1")
    args = parser.parse_args()
    if args.pilot_episodes < 2 or args.dev_episodes < 2 or args.horizon < 16 or args.bootstrap < 100:
        raise ValueError("need episodes>=2, horizon>=16 and bootstrap>=100")
    if args.pilot_seed < 0 or args.dev_seed < 0 or args.pilot_seed == args.dev_seed:
        raise ValueError("seeds must be distinct nonnegative integers")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "status.json", {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    invariants = check_invariants()
    print("invariants passed", flush=True)
    grids = {m: param_grid(m) for m in METHODS}
    if any(len(configs) != 24 for configs in grids.values()):
        raise AssertionError("all seven methods require exactly 24 configurations")
    historical = sim.load_historical_proxy()
    proxy = np.array([historical["counts"][name]["rate"] for name in sim.OPERATIONS])
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode}
                 for name, s in sim.BASE_SCENARIOS.items()
                 for mode in ("ideal_correct", "historical_sft_proxy")}
    pilot_cfg = sim.Config(episodes=args.pilot_episodes, horizon=args.horizon, seed=args.pilot_seed, bootstrap=args.bootstrap)
    dev_cfg = sim.Config(episodes=args.dev_episodes, horizon=args.horizon, seed=args.dev_seed, bootstrap=args.bootstrap)
    seeds = {phase: {name: world_seed(seed, name.split("__", 1)[0]) for name in scenarios}
             for phase, seed in (("pilot", args.pilot_seed), ("dev", args.dev_seed))}
    # All four base environments have distinct seeds; no pilot seed equals a dev seed.
    if set(seeds["pilot"].values()) & set(seeds["dev"].values()):
        raise ValueError("pilot and dev world seeds overlap")
    pilot_rows = []
    scores = {method: np.zeros(24, dtype=float) for method in METHODS}
    for scenario_id, scenario in scenarios.items():
        world = make_data(pilot_cfg, scenario, seeds["pilot"][scenario_id])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        for method in METHODS:
            result = run_method(pilot_cfg, scenario, method, grids[method], world, rates)
            per_config = result["proxy_pass_rate"].mean(axis=1)
            scores[method] += per_config / len(scenarios)
            for idx, value in enumerate(per_config):
                pilot_rows.append({"scenario": scenario_id, "method": method, "config_index": idx,
                                   "config_json": json.dumps(grids[method][idx], sort_keys=True),
                                   "pilot_mean_proxy_pass_rate": float(value), "episodes": pilot_cfg.episodes,
                                   "world_seed": seeds["pilot"][scenario_id]})
        print(f"pilot completed {scenario_id}", flush=True)
        sim.write_rows(args.out / "pilot_config_results_partial.csv", pilot_rows)
    selected = {m: {"config_index": int(np.argmax(scores[m])),
                    "parameters": grids[m][int(np.argmax(scores[m]))],
                    "pilot_macro_proxy_pass_rate": float(np.max(scores[m]))} for m in METHODS}
    sim.write_rows(args.out / "pilot_config_results.csv", pilot_rows)
    write_json(args.out / "selected_parameters.json", selected)
    write_json(args.out / "status.json", {"state": "running_development", "pilot_complete": True})
    metric_rows, pair_rows, episode_rows, traces = [], [], [], []
    metrics = ("proxy_pass_rate", "accuracy", "mean_reward", "post_shift_accuracy", "mean_epsilon",
               "final_valence", "final_arousal")
    baselines = ("fixed_epsilon", "global_epsilon", "q_softmax", "local_gate", "valence_only", "ucb1")
    for scenario_id, scenario in scenarios.items():
        world = make_data(dev_cfg, scenario, seeds["dev"][scenario_id])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        result = {}
        for method in METHODS:
            result[method] = run_method(dev_cfg, scenario, method, [selected[method]["parameters"]],
                                        world, rates, keep_trace=True)
            for record in result[method]["trace"]:
                traces.append({"scenario": scenario_id, "method": method, "episode": 0, **record})
            for metric in metrics:
                vals = result[method][metric][0]
                valid = vals[np.isfinite(vals)]
                metric_rows.append({"scenario": scenario_id, "method": method, "metric": metric,
                                    "mean": float(valid.mean()) if valid.size else math.nan,
                                    "valid_episodes": int(valid.size), "total_episodes": dev_cfg.episodes})
            for i in range(dev_cfg.episodes):
                episode_rows.append({"scenario": scenario_id, "method": method, "episode": i,
                                     **{m: float(result[method][m][0, i]) for m in metrics}})
        for baseline in baselines:
            for metric in ("proxy_pass_rate", "accuracy", "post_shift_accuracy"):
                diff = result["global_gate"][metric][0] - result[baseline][metric][0]
                valid = diff[np.isfinite(diff)]
                rng = np.random.default_rng(seeds["dev"][scenario_id] + 500 + len(metric))
                low, high = sim.percentile_ci(valid, rng, args.bootstrap)
                pair_rows.append({"scenario": scenario_id, "candidate": "global_gate", "baseline": baseline,
                                  "metric": metric, "mean_difference": float(valid.mean()) if valid.size else math.nan,
                                  "ci95_low": low, "ci95_high": high, "valid_episodes": len(valid)})
        print(f"development completed {scenario_id}", flush=True)
    sim.write_rows(args.out / "dev_metrics.csv", metric_rows)
    sim.write_rows(args.out / "dev_pairs.csv", pair_rows)
    sim.write_rows(args.out / "dev_episode_metrics.csv", episode_rows)
    sim.write_rows(args.out / "dev_sample_traces.csv", traces)
    metadata = {"methods": METHODS, "parameter_grids": grids, "selected": selected,
                "pilot_config": asdict(pilot_cfg), "dev_config": asdict(dev_cfg), "scenarios": scenarios,
                "world_seeds": seeds, "historical_proxy": historical, "invariants": invariants,
                "code_sha256": {p.name: file_hash(p) for p in (Path(__file__), Path(sim.__file__),
                                    Path(comparison.__file__), Path(previous.__file__))},
                "numpy": np.__version__, "python": sys.version, "platform": platform.platform(),
                "pilot_selection": "24 configs/method; equally weighted eight-scenario proxy-pass mean; first tie wins",
                "bootstrap": "paired within scenario, independent episode unit, 2000 percentile bootstrap samples",
                "role": "exploratory development; may guide next round; not locked final evaluation"}
    write_json(args.out / "metadata.json", metadata)
    write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat(),
                                         "pilot_rows": len(pilot_rows), "dev_episodes_rows": len(episode_rows)})
    print(json.dumps({"status": "complete", "out": str(args.out), "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
