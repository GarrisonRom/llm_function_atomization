#!/usr/bin/env python3
"""Reproducible synthetic simulator for cognitive-affective state coupling.

This is a mechanism sandbox, not a human-outcome model. It implements the
equations documented in README.md and keeps episodes as the statistical unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


OPERATIONS = ("produce", "judge", "choose", "change")
POLICIES = (
    "q_fixed",
    "appraisal_readout",
    "coupled_appraisal",
    "fixed_budget_matched",
    "random",
    "oracle",
)


@dataclass(frozen=True)
class Config:
    episodes: int = 2048
    horizon: int = 120
    seed: int = 20261127
    alpha: float = 0.15
    gamma: float = 0.90
    rho: float = 0.20
    d_scale: float = 0.20
    fixed_epsilon: float = 0.12
    epsilon_min: float = 0.02
    epsilon_max: float = 0.65
    bootstrap: int = 1000
    drift_at_fraction: float = 0.5


BASE_SCENARIOS = {
    "stationary_clean": {"reliability": 0.82, "drift": False, "transition_noise": 0.04},
    "stationary_noisy": {"reliability": 0.58, "drift": False, "transition_noise": 0.12},
    "mid_episode_mapping_shift": {"reliability": 0.82, "drift": True, "transition_noise": 0.04},
    "mid_episode_shift_noisy": {"reliability": 0.58, "drift": True, "transition_noise": 0.12},
}


def load_historical_proxy() -> dict:
    """Read historical SFT counts, without treating them as semantic ground truth."""
    root = Path(__file__).resolve().parents[2]
    path = root / "outputs/experiments/scale_four_operations_v0_2/summary_final_test_v0_2.json"
    raw = path.read_bytes()
    source = json.loads(raw)
    if source.get("status") != "complete":
        raise ValueError("Historical source summary is not marked complete")
    counts = {}
    for op in OPERATIONS:
        record = source["summary"][op]["sft"]
        n, passed = int(record["n"]), int(record["proxy_success"])
        if n <= 0 or not 0 <= passed <= n:
            raise ValueError(f"Invalid proxy numerator/denominator for {op}")
        counts[op] = {"numerator": passed, "denominator": n, "rate": passed / n}
    return {"relative_source": str(path.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(),
            "condition": "sft", "field": "summary.{operation}.sft.proxy_success / n",
            "status": "historical_exploratory_proxy_not_validated_ground_truth", "counts": counts}


def clip(x: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return np.clip(x, lo, hi)


def make_world(cfg: Config, scenario: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate external latent goals and observations before policy execution."""
    e, h = cfg.episodes, cfg.horizon
    goals = np.empty((e, h + 1), dtype=np.int64)
    goals[:, 0] = rng.integers(0, 4, size=e)
    for t in range(1, h + 1):
        stay = rng.random(e) >= scenario["transition_noise"]
        fresh = rng.integers(0, 4, size=e)
        goals[:, t] = np.where(stay, goals[:, t - 1], fresh)

    obs = np.empty((e, h + 1), dtype=np.int64)
    obs[:, :] = goals
    if scenario["drift"]:
        drift_at = int(h * cfg.drift_at_fraction)
        obs[:, drift_at:] = (goals[:, drift_at:] + 1) % 4
    reliability = float(scenario["reliability"])
    wrong = rng.integers(1, 4, size=(e, h + 1))
    # The wrong label is sampled by a cyclic offset, so it is never the true label.
    wrong = (obs + wrong) % 4
    correct = rng.random((e, h + 1)) < reliability
    obs[:, :] = np.where(correct, obs, wrong)
    return goals, obs


def choose_q_action(q: np.ndarray, state: np.ndarray, explore: np.ndarray,
                    u_explore: np.ndarray, u_action: np.ndarray) -> np.ndarray:
    """Epsilon greedy choice with shared random streams and random tie breaking."""
    rows = q[np.arange(q.shape[0]), state]
    ties = np.isclose(rows, rows.max(axis=1, keepdims=True), rtol=0.0, atol=1e-12)
    desired = np.floor(u_action * ties.sum(axis=1)).astype(np.int64)
    greedy = ((ties.cumsum(axis=1) - 1 == desired[:, None]) & ties).argmax(axis=1)
    random_action = np.minimum((u_action * 4).astype(np.int64), 3)
    return np.where(u_explore < explore, random_action, greedy)


def run_policy(cfg: Config, scenario: dict, policy: str, goals: np.ndarray,
               obs: np.ndarray, u_explore: np.ndarray, u_action: np.ndarray,
               u_outcome: np.ndarray, pass_probabilities: np.ndarray,
               fixed_epsilon: float) -> dict[str, np.ndarray]:
    e, h = cfg.episodes, cfg.horizon
    q = np.zeros((e, 4, 4), dtype=np.float64)
    counts = np.zeros((e, 4, 4, 4), dtype=np.float64)
    valence = np.zeros(e, dtype=np.float64)
    arousal = np.zeros(e, dtype=np.float64)
    rewards = np.zeros((e, h), dtype=np.float64)
    correct = np.zeros((e, h), dtype=np.float64)
    proxy_passes = np.zeros((e, h), dtype=np.float64)
    eps_hist = np.zeros((e, h), dtype=np.float64)
    v_hist = np.zeros((e, h), dtype=np.float64)
    a_hist = np.zeros((e, h), dtype=np.float64)
    app_hist = np.zeros((e, h, 4), dtype=np.float64)
    actions = np.zeros((e, h), dtype=np.int64)
    deltas = np.zeros((e, h), dtype=np.float64)

    for t in range(h):
        state = obs[:, t]
        if policy == "coupled_appraisal":
            epsilon = clip(fixed_epsilon + 0.80 * np.maximum(0.0, -valence)
                           + 0.20 * arousal, cfg.epsilon_min, cfg.epsilon_max)
        elif policy == "fixed_budget_matched":
            epsilon = np.full(e, fixed_epsilon)
        elif policy == "random":
            epsilon = np.ones(e)
        elif policy == "oracle":
            epsilon = np.zeros(e)
        else:
            epsilon = np.full(e, cfg.fixed_epsilon)

        if policy == "oracle":
            action = goals[:, t].copy()
        else:
            action = choose_q_action(q, state, epsilon, u_explore[:, t], u_action[:, t])
        target = goals[:, t]
        ok = (action == target).astype(np.float64)
        passed = ((ok > 0) & (u_outcome[:, t] < pass_probabilities[target])).astype(np.float64)
        reward = np.where(passed > 0, 1.0, -0.25)
        next_state = obs[:, t + 1]
        next_max = q[np.arange(e), next_state].max(axis=1) if t + 1 < h else 0.0
        old_q = q[np.arange(e), state, action].copy()
        td_raw = reward + (cfg.gamma * next_max if t + 1 < h else 0.0) - old_q
        delta = cfg.alpha * td_raw

        denom = counts[np.arange(e), state, action].sum(axis=1) + 4.0
        seen = counts[np.arange(e), state, action, next_state]
        suddenness = 1.0 - (seen + 1.0) / denom
        relevance = np.minimum(1.0, np.abs(delta) / cfg.d_scale)
        conduciveness = (np.clip(delta, -1.0, 1.0) + 1.0) / 2.0
        mean_next = q[np.arange(e), next_state].mean(axis=1)
        min_next = q[np.arange(e), next_state].min(axis=1)
        power = np.maximum(0.0, mean_next - min_next)
        app = np.stack((suddenness, relevance, conduciveness, power), axis=1)

        if policy != "oracle":
            q[np.arange(e), state, action] = old_q + delta

        if policy in ("appraisal_readout", "coupled_appraisal"):
            valence = (1.0 - cfg.rho) * valence + cfg.rho * (2.0 * conduciveness - 1.0)
            arousal = (1.0 - cfg.rho) * arousal + cfg.rho * np.clip(suddenness * relevance, 0.0, 1.0)
        counts[np.arange(e), state, action, next_state] += 1.0

        rewards[:, t] = reward
        correct[:, t] = ok
        proxy_passes[:, t] = passed
        eps_hist[:, t] = epsilon
        v_hist[:, t] = valence
        a_hist[:, t] = arousal
        app_hist[:, t, :] = app
        actions[:, t] = action
        deltas[:, t] = delta

    drift_at = int(h * cfg.drift_at_fraction)
    post = correct[:, drift_at:].mean(axis=1) if scenario["drift"] else np.full(e, np.nan)
    rolling = np.zeros(e, dtype=np.float64)
    if scenario["drift"]:
        for i in range(e):
            found = h - drift_at
            for j in range(drift_at, h - 7):
                if correct[i, j:j + 8].mean() >= 0.75:
                    found = j - drift_at
                    break
            rolling[i] = found
    else:
        rolling[:] = np.nan
    unrecovered = (rolling == h - drift_at).astype(np.float64) if scenario["drift"] else np.full(e, np.nan)
    return {
        "accuracy": correct.mean(axis=1),
        "proxy_pass_rate": proxy_passes.mean(axis=1),
        "mean_reward": rewards.mean(axis=1),
        "post_shift_accuracy": post,
        "recovery_steps": rolling,
        "unrecovered_fraction": unrecovered,
        "mean_epsilon": eps_hist.mean(axis=1),
        "final_valence": v_hist[:, -1] if policy in ("appraisal_readout", "coupled_appraisal") else np.full(e, np.nan),
        "final_arousal": a_hist[:, -1] if policy in ("appraisal_readout", "coupled_appraisal") else np.full(e, np.nan),
        "actions": actions,
        "rewards": rewards,
        "correct": correct,
        "proxy_passes": proxy_passes,
        "deltas": deltas,
        "eps_hist": eps_hist,
        "v_hist": v_hist,
        "a_hist": a_hist,
        "app_hist": app_hist,
    }


def percentile_ci(values: np.ndarray, rng: np.random.Generator, reps: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan, math.nan
    indices = rng.integers(0, values.size, size=(reps, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127")
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    cfg = Config(episodes=args.episodes, horizon=args.horizon, seed=args.seed)
    if cfg.episodes < 2 or cfg.horizon < 16:
        raise ValueError("episodes must be >= 2 and horizon must be >= 16")
    args.out.mkdir(parents=True, exist_ok=True)
    historical_proxy = load_historical_proxy()
    proxy_rates = np.array([historical_proxy["counts"][op]["rate"] for op in OPERATIONS])
    scenarios = {
        f"{name}__{mode}": {**scenario, "outcome_mode": mode}
        for name, scenario in BASE_SCENARIOS.items()
        for mode in ("ideal_correct", "historical_sft_proxy")
    }

    # A separate pilot fixes the exploration budget for the matched baseline.
    pilot_cfg = Config(episodes=max(256, cfg.episodes // 8), horizon=cfg.horizon,
                       seed=cfg.seed + 10000)
    pilot_rows: dict[str, float] = {}
    for name, scenario in scenarios.items():
        name_seed = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")
        pilot_rng = np.random.default_rng(pilot_cfg.seed + name_seed)
        goals, obs = make_world(pilot_cfg, scenario, pilot_rng)
        ue = pilot_rng.random((pilot_cfg.episodes, pilot_cfg.horizon))
        ua = pilot_rng.random((pilot_cfg.episodes, pilot_cfg.horizon))
        uo = pilot_rng.random((pilot_cfg.episodes, pilot_cfg.horizon))
        probs = proxy_rates if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        coupled = run_policy(pilot_cfg, scenario, "coupled_appraisal", goals, obs, ue, ua,
                             uo, probs, pilot_cfg.fixed_epsilon)
        pilot_rows[name] = float(coupled["mean_epsilon"].mean())

    metrics: list[dict] = []
    effects: list[dict] = []
    trajectory: list[dict] = []
    summary_meta = {"config": asdict(cfg), "scenarios": scenarios, "pilot_mean_epsilon": pilot_rows,
                    "historical_proxy": historical_proxy, "numpy": np.__version__,
                    "policies": POLICIES, "operations": OPERATIONS,
                    "python": sys.version, "platform": platform.platform(),
                    "created_utc": datetime.now(timezone.utc).isoformat()}

    for scenario_id, scenario in scenarios.items():
        # Identical base-world seeds make outcome-mode sensitivity comparisons
        # share external goals, observations, and decision/outcome uniforms.
        base_name = scenario_id.split("__", 1)[0]
        name_seed = int.from_bytes(hashlib.sha256(base_name.encode("utf-8")).digest()[:4], "big")
        seed = cfg.seed + name_seed
        rng = np.random.default_rng(seed)
        goals, obs = make_world(cfg, scenario, rng)
        ue = rng.random((cfg.episodes, cfg.horizon))
        ua = rng.random((cfg.episodes, cfg.horizon))
        uo = rng.random((cfg.episodes, cfg.horizon))
        probs = proxy_rates if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        results = {}
        for policy in POLICIES:
            eps = pilot_rows[scenario_id] if policy == "fixed_budget_matched" else cfg.fixed_epsilon
            results[policy] = run_policy(cfg, scenario, policy, goals, obs, ue, ua, uo, probs, eps)
            for metric in ("accuracy", "proxy_pass_rate", "mean_reward", "post_shift_accuracy", "recovery_steps",
                           "unrecovered_fraction", "mean_epsilon", "final_valence", "final_arousal"):
                vals = results[policy][metric]
                valid = vals[np.isfinite(vals)]
                lo, hi = percentile_ci(vals, np.random.default_rng(seed + len(metric)), cfg.bootstrap)
                metrics.append({"scenario": scenario_id, "policy": policy, "metric": metric,
                                "mean": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi,
                                "episodes": cfg.episodes, "valid_episodes": int(valid.size)})

        if not np.array_equal(results["q_fixed"]["actions"], results["appraisal_readout"]["actions"]):
            raise RuntimeError("readout-only policy changed actions despite a shared random stream")

        for baseline in ("q_fixed", "fixed_budget_matched"):
            for metric in ("accuracy", "proxy_pass_rate", "mean_reward", "post_shift_accuracy", "recovery_steps", "unrecovered_fraction"):
                diff = results["coupled_appraisal"][metric] - results[baseline][metric]
                valid = diff[np.isfinite(diff)]
                lo, hi = percentile_ci(diff, np.random.default_rng(seed + 777 + len(metric)), cfg.bootstrap)
                effects.append({"scenario": scenario_id, "candidate": "coupled_appraisal",
                                "baseline": baseline, "metric": metric,
                                "mean_difference": float(valid.mean()) if valid.size else math.nan,
                                "ci95_low": lo, "ci95_high": hi, "episodes": cfg.episodes,
                                "valid_episodes": int(valid.size)})

        # Full trace for one shared external episode, using the coupled policy.
        r = results["coupled_appraisal"]
        for t in range(cfg.horizon):
            trajectory.append({"scenario": scenario_id, "episode": 0, "t": t,
                               "true_operation": OPERATIONS[int(goals[0, t])],
                               "observed_operation": OPERATIONS[int(obs[0, t])],
                               "action": OPERATIONS[int(r["actions"][0, t])],
                               "action_correct": bool(r["correct"][0, t]),
                               "simulated_proxy_pass": bool(r["proxy_passes"][0, t]),
                               "reward": float(r["rewards"][0, t]),
                               "td_delta": float(r["deltas"][0, t]),
                               "suddenness": float(r["app_hist"][0, t, 0]),
                               "goal_relevance": float(r["app_hist"][0, t, 1]),
                               "goal_conduciveness": float(r["app_hist"][0, t, 2]),
                               "power": float(r["app_hist"][0, t, 3]),
                               "valence": float(r["v_hist"][0, t]),
                               "arousal": float(r["a_hist"][0, t]),
                               "epsilon": float(r["eps_hist"][0, t])})

    write_rows(args.out / "metrics_long.csv", metrics)
    write_rows(args.out / "paired_effects.csv", effects)
    write_rows(args.out / "sample_trajectory.csv", trajectory)
    (args.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (args.out / "run_metadata.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    # A mechanical sanity check: readout-only must not change behavior.
    summary_meta["readout_behavior_check"] = "passed for every scenario: actions equal at all episodes and steps"
    (args.out / "run_metadata.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "metrics_rows": len(metrics),
                      "effect_rows": len(effects), "trajectory_rows": len(trajectory)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
