#!/usr/bin/env python3
"""Select a softmax temperature on separate pilot episodes, then evaluate once.

Adapted affective and Q-only policies share the same grid and pilot budget.
The original candidate coefficients are fixed; the comparison is exploratory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import compare_literature as cmp
import simulate as sim


GRID = (0.05, 0.1, 0.2, 0.4, 0.8)


def run_temp(cfg, scenario, with_affect, temperature, goals, obs, ua, uo, rates):
    e, h = cfg.episodes, cfg.horizon
    rows = np.arange(e)
    q = np.zeros((e, 4, 4))
    p = np.zeros_like(q)
    a = np.zeros_like(q)
    actions = np.zeros((e, h), dtype=np.int64)
    correct = np.zeros((e, h))
    passed_history = np.zeros((e, h))
    rewards = np.zeros((e, h))
    for t in range(h):
        state = obs[:, t]
        score = 0.5 * q[rows, state]
        if with_affect:
            score = score + 0.5 * p[rows, state] * a[rows, state]
        action = cmp.categorical_softmax(score, ua[:, t], temperature)
        right = action == goals[:, t]
        passed = right & (uo[:, t] < rates[goals[:, t]])
        reward = np.where(passed, 1.0, -0.25)
        next_q = q[rows, obs[:, t + 1]].max(axis=1) if t + 1 < h else np.zeros(e)
        delta = cfg.alpha * (reward + cfg.gamma * next_q - q[rows, state, action])
        q[rows, state, action] += delta
        if with_affect:
            p[rows, state, action] = 0.8 * p[rows, state, action] + 0.2 * (2.0 * passed - 1.0)
            a[rows, state, action] = 0.8 * a[rows, state, action] + 0.2 * np.minimum(1.0, np.abs(delta) / 0.2)
        actions[:, t], correct[:, t], passed_history[:, t], rewards[:, t] = action, right, passed, reward
    return cmp.finish(cfg, scenario, actions, correct, passed_history, rewards, np.full((e, h), np.nan))


def draw_world(cfg, scenario, seed):
    rng = np.random.default_rng(seed)
    goals, obs = sim.make_world(cfg, scenario, rng)
    ue, ua, uo = (rng.random((cfg.episodes, cfg.horizon)) for _ in range(3))
    return goals, obs, ue, ua, uo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--pilot", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_temperature")
    args = ap.parse_args()
    if args.episodes < 2 or args.pilot < 2:
        raise ValueError("episodes and pilot must be at least 2")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = sim.Config(episodes=args.episodes, horizon=120, seed=args.seed)
    pcfg = sim.Config(episodes=args.pilot, horizon=120, seed=args.seed + 20000)
    hist = sim.load_historical_proxy()
    hist_rates = np.array([hist["counts"][op]["rate"] for op in sim.OPERATIONS])
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode}
                 for name, s in sim.BASE_SCENARIOS.items()
                 for mode in ("ideal_correct", "historical_sft_proxy")}
    pilot_rows, metrics, effects = [], [], []
    selected = {}
    for scenario_id, scenario in scenarios.items():
        rates = hist_rates if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        name = scenario_id.split("__", 1)[0]
        sseed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
        pg, po, pe, pa, pu = draw_world(pcfg, scenario, pcfg.seed + sseed)
        selected[scenario_id] = {}
        for with_affect, name_policy in ((False, "softmax_q_tuned"), (True, "kuremoto_adapt_tuned")):
            scores = []
            for temperature in GRID:
                res = run_temp(pcfg, scenario, with_affect, temperature, pg, po, pa, pu, rates)
                score = float(res["proxy_pass_rate"].mean())
                scores.append(score)
                pilot_rows.append({"scenario": scenario_id, "policy": name_policy, "temperature": temperature,
                                   "pilot_proxy_pass": score, "pilot_episodes": pcfg.episodes})
            best_idx = int(np.argmax(scores))  # grid ascending; first wins a tie
            selected[scenario_id][name_policy] = GRID[best_idx]
        goals, obs, ue, ua, uo = draw_world(cfg, scenario, cfg.seed + sseed)
        results = {
            "softmax_q_tuned": run_temp(cfg, scenario, False, selected[scenario_id]["softmax_q_tuned"], goals, obs, ua, uo, rates),
            "kuremoto_adapt_tuned": run_temp(cfg, scenario, True, selected[scenario_id]["kuremoto_adapt_tuned"], goals, obs, ua, uo, rates),
            "coupled_candidate_fixed": sim.run_policy(cfg, scenario, "coupled_appraisal", goals, obs, ue, ua, uo, rates, cfg.fixed_epsilon),
            "contextual_ucb1": cmp.run_adapted(cfg, scenario, "contextual_ucb1", goals, obs, ue, ua, uo, rates),
        }
        for name_policy, r in results.items():
            for metric in cmp.METRICS[:-1]:
                vals = r[metric]
                valid = vals[np.isfinite(vals)]
                lo, hi = sim.percentile_ci(vals, np.random.default_rng(cfg.seed + sseed + len(metric)), cfg.bootstrap)
                metrics.append({"scenario": scenario_id, "policy": name_policy, "metric": metric,
                                "mean": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi, "valid_episodes": len(valid)})
        for baseline in ("softmax_q_tuned", "kuremoto_adapt_tuned", "contextual_ucb1"):
            for metric in cmp.METRICS[:-1]:
                vals = results["coupled_candidate_fixed"][metric] - results[baseline][metric]
                valid = vals[np.isfinite(vals)]
                lo, hi = sim.percentile_ci(vals, np.random.default_rng(cfg.seed + sseed + len(metric) + 777), cfg.bootstrap)
                effects.append({"scenario": scenario_id, "baseline": baseline, "metric": metric,
                                "candidate_minus_baseline": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi, "valid_episodes": len(valid)})
        print(f"selected and evaluated {scenario_id}: {selected[scenario_id]}", flush=True)
    sim.write_rows(args.out / "pilot_grid.csv", pilot_rows)
    sim.write_rows(args.out / "metrics.csv", metrics)
    sim.write_rows(args.out / "effects.csv", effects)
    meta = {"evaluation_config": asdict(cfg), "pilot_config": asdict(pcfg), "temperature_grid": GRID,
            "selected_temperature": selected, "optimization_metric": "pilot mean proxy_pass_rate",
            "tie_rule": "smallest temperature wins", "historical_proxy": hist,
            "pilot_seed_offset": 20000, "evaluation_seed": args.seed,
            "candidate_note": "candidate hyperparameters are fixed and not tuned",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "comparison_script_sha256": hashlib.sha256(Path(cmp.__file__).read_bytes()).hexdigest()}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"finished {args.out}", flush=True)


if __name__ == "__main__":
    main()
