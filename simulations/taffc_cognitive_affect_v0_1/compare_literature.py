#!/usr/bin/env python3
"""Paired policy comparison in the local, synthetic TAFFC sandbox.

The Zhang and Kuremoto policies are *adaptations*, not full reproductions of
their original tasks. See LITERATURE_MODELS_20261127.md for exact equations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import simulate as sim


POLICIES = (
    "q_fixed_012", "zhang_readout_adapt", "zhang_author_q_params",
    "coupled_candidate", "fixed_budget_matched", "softmax_q_only",
    "kuremoto_policy_adapt", "contextual_ucb1",
)
METRICS = ("accuracy", "proxy_pass_rate", "mean_reward", "post_shift_accuracy",
           "recovery_steps", "unrecovered_fraction", "mean_epsilon")


def uniform_tie_choice(scores: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Choose uniformly among exact numerical maxima, with a fixed tolerance."""
    ties = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    ranks = np.floor(uniforms * ties.sum(axis=1)).astype(np.int64)
    return ((ties.cumsum(axis=1) - 1 == ranks[:, None]) & ties).argmax(axis=1)


def categorical_softmax(scores: np.ndarray, uniforms: np.ndarray, temperature: float) -> np.ndarray:
    shifted = scores / temperature
    shifted -= shifted.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    probs = weights / weights.sum(axis=1, keepdims=True)
    # u is in [0, 1); clipping the result handles floating point roundoff.
    return np.minimum((uniforms[:, None] >= np.cumsum(probs, axis=1)).sum(axis=1), 3)


def finish(cfg: sim.Config, scenario: dict, actions: np.ndarray, correct: np.ndarray,
           passes: np.ndarray, rewards: np.ndarray, eps: np.ndarray,
           appraisal: np.ndarray | None = None) -> dict:
    e, h = cfg.episodes, cfg.horizon
    drift = int(h * cfg.drift_at_fraction)
    if scenario["drift"]:
        post = correct[:, drift:].mean(axis=1)
        # First 8-step window with at least 6 successes; otherwise right censored.
        hit = np.stack([correct[:, j:j + 8].sum(axis=1) >= 6
                        for j in range(drift, h - 7)], axis=1)
        recovery = np.where(hit.any(axis=1), hit.argmax(axis=1), h - drift).astype(float)
        unrecovered = (~hit.any(axis=1)).astype(float)
    else:
        post = np.full(e, np.nan)
        recovery = np.full(e, np.nan)
        unrecovered = np.full(e, np.nan)
    result = {"actions": actions, "correct": correct, "proxy_passes": passes,
              "rewards": rewards, "accuracy": correct.mean(axis=1),
              "proxy_pass_rate": passes.mean(axis=1), "mean_reward": rewards.mean(axis=1),
              "post_shift_accuracy": post, "recovery_steps": recovery,
              "unrecovered_fraction": unrecovered, "mean_epsilon": (np.full(e, np.nan)
                  if np.isnan(eps).all() else eps.mean(axis=1)),
              "eps_hist": eps}
    if appraisal is not None:
        result["app_hist"] = appraisal
    return result


def run_adapted(cfg: sim.Config, scenario: dict, policy: str, goals: np.ndarray,
                obs: np.ndarray, ue: np.ndarray, ua: np.ndarray, uo: np.ndarray,
                pass_prob: np.ndarray) -> dict:
    e, h = cfg.episodes, cfg.horizon
    row = np.arange(e)
    q = np.zeros((e, 4, 4), dtype=np.float64)
    visits = np.zeros((e, 4, 4), dtype=np.int64)
    successes = np.zeros((e, 4, 4), dtype=np.float64)
    transit = np.zeros((e, 4, 4, 4), dtype=np.int64)
    pleasure = np.zeros((e, 4, 4), dtype=np.float64)
    arousal = np.zeros((e, 4, 4), dtype=np.float64)
    actions = np.zeros((e, h), dtype=np.int64)
    correct = np.zeros((e, h), dtype=np.float64)
    passes = np.zeros((e, h), dtype=np.float64)
    rewards = np.zeros((e, h), dtype=np.float64)
    eps = np.full((e, h), np.nan)
    app = np.full((e, h, 4), np.nan)
    alpha = 0.30 if policy == "zhang_author_q_params" else cfg.alpha
    for t in range(h):
        state = obs[:, t]
        qstate = q[row, state]
        if policy in ("zhang_readout_adapt", "zhang_author_q_params"):
            ep = 0.30 if policy == "zhang_author_q_params" else cfg.fixed_epsilon
            action = sim.choose_q_action(q, state, np.full(e, ep), ue[:, t], ua[:, t])
            eps[:, t] = ep
        elif policy in ("softmax_q_only", "kuremoto_policy_adapt"):
            # Paper policy form, with separate action-specific affect estimates.
            score = 0.5 * qstate
            if policy == "kuremoto_policy_adapt":
                score = score + 0.5 * pleasure[row, state] * arousal[row, state]
            action = categorical_softmax(score, ua[:, t], temperature=0.4)
        elif policy == "contextual_ucb1":
            n = visits[row, state]
            v = successes[row, state]
            unseen = n == 0
            any_unseen = unseen.any(axis=1)
            total = np.maximum(n.sum(axis=1), 1)
            score = v / np.maximum(n, 1) + np.sqrt(2.0 * np.log(total[:, None]) / np.maximum(n, 1))
            score = np.where(any_unseen[:, None], np.where(unseen, 1.0, 0.0), score)
            action = uniform_tie_choice(score, ua[:, t])
        else:
            raise ValueError(f"unknown policy: {policy}")
        target = goals[:, t]
        ok = action == target
        passed = ok & (uo[:, t] < pass_prob[target])
        reward = np.where(passed, 1.0, -0.25)
        nextstate = obs[:, t + 1]
        nextmax = q[row, nextstate].max(axis=1) if t + 1 < h else np.zeros(e)
        delta = alpha * (reward + cfg.gamma * nextmax - q[row, state, action])
        q[row, state, action] += delta
        visits[row, state, action] += 1
        successes[row, state, action] += passed
        transit[row, state, action, nextstate] += 1
        if policy == "kuremoto_policy_adapt":
            # Local substitutions for the paper's unavailable spatial signals.
            pleasure[row, state, action] = 0.8 * pleasure[row, state, action] + 0.2 * (2.0 * passed - 1.0)
            arousal[row, state, action] = 0.8 * arousal[row, state, action] + 0.2 * np.minimum(1.0, np.abs(delta) / 0.2)
        if policy in ("zhang_readout_adapt", "zhang_author_q_params"):
            total = transit[row, state, action].sum(axis=1)
            sudden = 1.0 - transit[row, state, action, nextstate] / total
            relev = np.minimum(1.0, np.abs(delta))
            conduc = (np.clip(delta, -1.0, 1.0) + 1.0) / 2.0
            # The paper's chosen state is mapped to the next observed state.
            nq = q[row, nextstate]
            avg, mn, mx = nq.mean(axis=1), nq.min(axis=1), nq.max(axis=1)
            use_max = np.abs(mn) < mx
            denom = np.where(use_max, mx, mn)
            numerator = np.where(use_max, mx - avg, mn - avg)
            power = np.divide(np.abs(numerator), np.abs(denom), out=np.zeros(e), where=denom != 0)
            app[:, t] = np.stack([sudden, relev, conduc, power], axis=1)
        actions[:, t], correct[:, t], passes[:, t], rewards[:, t] = action, ok, passed, reward
    return finish(cfg, scenario, actions, correct, passes, rewards, eps, app)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_literature")
    args = ap.parse_args()
    cfg = sim.Config(episodes=args.episodes, horizon=args.horizon, seed=args.seed)
    if cfg.episodes < 2 or cfg.horizon < 16:
        raise ValueError("need episodes >= 2 and horizon >= 16")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    hist = sim.load_historical_proxy()
    rates = np.array([hist["counts"][op]["rate"] for op in sim.OPERATIONS])
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode}
                 for name, s in sim.BASE_SCENARIOS.items()
                 for mode in ("ideal_correct", "historical_sft_proxy")}
    pilot_cfg = sim.Config(episodes=max(256, cfg.episodes // 8), horizon=cfg.horizon, seed=cfg.seed + 10000)
    pilot_eps = {}
    for scenario_id, scenario in scenarios.items():
        sseed = int.from_bytes(hashlib.sha256(scenario_id.encode()).digest()[:4], "big")
        rng = np.random.default_rng(pilot_cfg.seed + sseed)
        goals, obs = sim.make_world(pilot_cfg, scenario, rng)
        uniforms = [rng.random((pilot_cfg.episodes, pilot_cfg.horizon)) for _ in range(3)]
        probs = rates if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        r = sim.run_policy(pilot_cfg, scenario, "coupled_appraisal", goals, obs,
                           *uniforms, probs, pilot_cfg.fixed_epsilon)
        pilot_eps[scenario_id] = float(r["mean_epsilon"].mean())
    metrics, effects, traces = [], [], []
    for scenario_id, scenario in scenarios.items():
        base_name = scenario_id.split("__", 1)[0]
        name_seed = int.from_bytes(hashlib.sha256(base_name.encode()).digest()[:4], "big")
        seed = cfg.seed + name_seed
        rng = np.random.default_rng(seed)
        goals, obs = sim.make_world(cfg, scenario, rng)
        ue, ua, uo = (rng.random((cfg.episodes, cfg.horizon)) for _ in range(3))
        probs = rates if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        res = {}
        res["q_fixed_012"] = sim.run_policy(cfg, scenario, "q_fixed", goals, obs, ue, ua, uo, probs, cfg.fixed_epsilon)
        res["coupled_candidate"] = sim.run_policy(cfg, scenario, "coupled_appraisal", goals, obs, ue, ua, uo, probs, cfg.fixed_epsilon)
        res["fixed_budget_matched"] = sim.run_policy(cfg, scenario, "fixed_budget_matched", goals, obs, ue, ua, uo, probs, pilot_eps[scenario_id])
        for policy in ("zhang_readout_adapt", "zhang_author_q_params", "softmax_q_only", "kuremoto_policy_adapt", "contextual_ucb1"):
            res[policy] = run_adapted(cfg, scenario, policy, goals, obs, ue, ua, uo, probs)
        if not np.array_equal(res["q_fixed_012"]["actions"], res["zhang_readout_adapt"]["actions"]):
            raise AssertionError("Zhang readout should not change decisions with matching Q parameters")
        for policy in POLICIES:
            for metric in METRICS:
                vals = res[policy][metric]
                valid = vals[np.isfinite(vals)]
                lo, hi = sim.percentile_ci(vals, np.random.default_rng(seed + len(metric)), cfg.bootstrap)
                metrics.append({"scenario": scenario_id, "policy": policy, "metric": metric,
                                "mean": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                                "valid_episodes": int(valid.size)})
        for baseline in (p for p in POLICIES if p != "coupled_candidate"):
            for metric in METRICS[:-1]:
                diff = res["coupled_candidate"][metric] - res[baseline][metric]
                valid = diff[np.isfinite(diff)]
                lo, hi = sim.percentile_ci(diff, np.random.default_rng(seed + 777 + len(metric)), cfg.bootstrap)
                effects.append({"scenario": scenario_id, "candidate": "coupled_candidate", "baseline": baseline,
                                "metric": metric, "mean_difference": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                                "valid_episodes": int(valid.size)})
        # Save a complete example episode for every policy, preserving the common world.
        for policy in POLICIES:
            r = res[policy]
            for t in range(cfg.horizon):
                traces.append({"scenario": scenario_id, "episode": 0, "policy": policy, "t": t,
                               "target": sim.OPERATIONS[int(goals[0, t])],
                               "observation": sim.OPERATIONS[int(obs[0, t])],
                               "action": sim.OPERATIONS[int(r["actions"][0, t])],
                               "correct": int(r["correct"][0, t]), "simulated_pass": int(r["proxy_passes"][0, t]),
                               "reward": float(r["rewards"][0, t]),
                               "epsilon": float(r["eps_hist"][0, t])})
        print(f"completed {scenario_id}", flush=True)
    sim.write_rows(args.out / "metrics_long.csv", metrics)
    sim.write_rows(args.out / "paired_effects.csv", effects)
    sim.write_rows(args.out / "sample_traces.csv", traces)
    meta = {"config": asdict(cfg), "scenarios": scenarios, "policies": POLICIES,
            "pilot_mean_epsilon": pilot_eps, "historical_proxy": hist,
            "q_alpha_zhang_author_params": 0.30, "epsilon_zhang_author_params": 0.30,
            "kuremoto_l": 0.5, "kuremoto_temperature": 0.4, "affect_ema": 0.2,
            "source_simulate_sha256": hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "numpy": np.__version__, "python": sys.version, "platform": platform.platform(),
            "readout_equivalence": "same actions as q_fixed_012 for every episode and step",
            "created_utc": datetime.now(timezone.utc).isoformat()}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "metric_rows": len(metrics), "effect_rows": len(effects)}))


if __name__ == "__main__":
    main()
