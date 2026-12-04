#!/usr/bin/env python3
"""Round 26: controlled expected-pass / Kuremoto / UCB fusion comparison.

The experiment freezes the Round-25 HMM calibration and tunes only the
additional fusion coefficients on independent pilot worlds.  All evaluation
methods then share the same worlds and random streams.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import iterative_tune_round1 as r1
import round14_calibrated_predictive_cusum as r14
import round24_q_pathway_factorial as r24
import round8_gated_memory as r8
import simulate as sim

ROOT = Path(__file__).resolve().parent
ROUND24_ROOT = ROOT / "run_20261129_round24_q_pathway_factorial"
ROUND25_ROOT = ROOT / "run_20261129_round25_fixed_calibration"
ROUND8_ROOT = ROOT / "run_20261127_round8"
ROUND18_ROOT = ROOT / "run_20261129_round18_estimated_parameter_hmm"
DEFAULT_OUT = ROOT / "run_20261130_round26_fusion_comparison"

SCENARIOS = tuple(r24.ALL_SCENARIO_ORDER)
PILOT_SEED = 2026120601
EVALUATION_SEED = 2026120602
FUSION_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0)
FUSION_BETAS = (0.01, 0.03, 0.1, 0.3, 1.0)
COMMON_METRICS = (
    "all_pass", "all_accuracy", "pre_pass", "pre_accuracy",
    "immediate_pass", "immediate_accuracy", "post_early_pass",
    "post_early_accuracy", "post_late_pass", "post_late_accuracy",
    "brier", "mean_eta",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values) -> float:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).any():
        return math.nan
    return float(np.nanmean(x))


def paired_ci(values: np.ndarray, seed: int, reps: int) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size < 2 or not np.isfinite(x).all():
        raise ValueError("paired bootstrap requires at least two finite episode values")
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, 64):
        stop = min(reps, start + 64)
        draws[start:stop] = x[rng.integers(0, x.size, (stop - start, x.size))].mean(axis=1)
    return float(x.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def macro_ci(values_by_scenario: dict[str, np.ndarray], seed: int,
             reps: int) -> tuple[float, float, float]:
    groups: dict[str, list[np.ndarray]] = {}
    for sid, values in values_by_scenario.items():
        groups.setdefault(sid.split("__", 1)[0], []).append(np.asarray(values, dtype=np.float64))
    if len(groups) != 4 or any(len(v) != 2 for v in groups.values()):
        raise ValueError("macro bootstrap expects four base worlds and two outcome modes")
    paired_groups = [np.mean(np.stack(v), axis=0) for _, v in sorted(groups.items())]
    rng = np.random.default_rng(seed)
    draws = np.zeros(reps, dtype=np.float64)
    for group in paired_groups:
        for start in range(0, reps, 64):
            stop = min(reps, start + 64)
            draws[start:stop] += group[rng.integers(0, group.size, (stop - start, group.size))].mean(axis=1) / 4.0
    point = float(np.mean([group.mean() for group in paired_groups]))
    return point, float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def load_sources() -> tuple[dict, dict, dict, dict, dict]:
    """Load frozen Round-24/25/8/18 artifacts and verify completion."""
    r24_status = json.loads((ROUND24_ROOT / "status.json").read_text(encoding="utf-8"))
    r25_status = json.loads((ROUND25_ROOT / "status.json").read_text(encoding="utf-8"))
    r8_status = json.loads((ROUND8_ROOT / "status.json").read_text(encoding="utf-8"))
    r18_status = json.loads((ROUND18_ROOT / "status.json").read_text(encoding="utf-8"))
    if any(x.get("state") != "complete" for x in (r24_status, r25_status, r8_status, r18_status)):
        raise ValueError("Round 24, 25, 8 and 18 must all be complete")
    r24_meta = json.loads((ROUND24_ROOT / "metadata.json").read_text(encoding="utf-8"))
    r25_meta = json.loads((ROUND25_ROOT / "metadata.json").read_text(encoding="utf-8"))
    r8_meta = json.loads((ROUND8_ROOT / "metadata.json").read_text(encoding="utf-8"))
    r18_estimates = json.loads((ROUND18_ROOT / "parameter_calibration" / "parameter_estimates.json").read_text(encoding="utf-8"))
    return r24_meta, r25_meta, r8_meta, r18_estimates, r24_status


def load_frozen_configuration(r24_meta: dict, r25_meta: dict, r8_meta: dict,
                              r18_estimates: dict) -> tuple[dict, dict, dict, dict]:
    selected24 = json.loads((ROUND24_ROOT / "Lfull_Ufull" / "selected_parameters.json").read_text(encoding="utf-8"))
    # Round 25 stores a compact snapshot; Round 24 is the authoritative full
    # record and supports both old and new field names.
    cal = selected24.get("probability_calibrator") or selected24.get("calibrator")
    if isinstance(cal, dict):
        calibrator = (float(cal["intercept"]), float(cal["slope"]))
    else:
        calibrator = (float(cal[0]), float(cal[1]))
    fixed = {
        "alarm_threshold": float(selected24["alarm_threshold"]),
        "gate_gain": float(selected24["gate_gain"]),
        "temperature": float(selected24["temperature"]),
        "calibrator": calibrator,
        "source_round24_selected_sha256": sha256_file(ROUND24_ROOT / "Lfull_Ufull" / "selected_parameters.json"),
    }
    # Use the frozen full q map and the same estimated rho/nu as Round 24.
    q_maps = json.loads((ROUND24_ROOT / "q_factorial_maps.json").read_text(encoding="utf-8"))
    q_full = q_maps["likelihood_q_maps"]["Lfull_Ufull"]
    estimates = {
        profile: {"rho": float(item["rho"]), "nu": float(item["nu"])}
        for profile, item in r18_estimates["parameter_profiles"].items()
    }
    selected8 = r8_meta["selected"]
    legacy = {
        "kuremoto_adapted": dict(selected8["kuremoto_adapted"]["parameters"]),
        "ucb1": dict(selected8["ucb1"]["parameters"]),
    }
    sources = {
        "round24_metadata_sha256": sha256_file(ROUND24_ROOT / "metadata.json"),
        "round25_metadata_sha256": sha256_file(ROUND25_ROOT / "metadata.json"),
        "round8_metadata_sha256": sha256_file(ROUND8_ROOT / "metadata.json"),
        "round18_parameter_sha256": sha256_file(ROUND18_ROOT / "parameter_calibration" / "parameter_estimates.json"),
    }
    return fixed, q_full, estimates, {"legacy": legacy, "sources": sources}


def make_world(cfg: sim.Config, scenario: dict, seed: int):
    # This is the same generator used by the previous rounds.  The outcome
    # mode is carried by the scenario only for selecting the q proxy below.
    return r1.make_data(cfg, scenario, seed)


def _profile_params(scenario_id: str, estimates: dict) -> tuple[str, float, float]:
    profile = r24.stable_profile_id(scenario_id)
    if profile not in estimates:
        raise ValueError(f"missing frozen HMM profile {profile}")
    return profile, float(estimates[profile]["rho"]), float(estimates[profile]["nu"])


def run_fused_hmm(scenario_id: str, cfg: sim.Config, world: tuple,
                  rates: np.ndarray, fixed: dict, q_full: dict,
                  estimates: dict, lam: float, beta: float,
                  target_mode: str = "expected_pass") -> dict:
    """Run expected-pass plus explicitly defined K/U terms.

    All arrays use shape [episodes, ...].  The action is selected before the
    current feedback is observed; posterior and memory are then updated.
    """
    if not np.isfinite(lam) or lam < 0 or not np.isfinite(beta) or beta < 0:
        raise ValueError("fusion coefficients must be finite and nonnegative")
    goals, obs, _, ua, uo = world
    E, horizon = cfg.episodes, cfg.horizon
    if goals.shape != (E, horizon + 1) or obs.shape != (E, horizon + 1):
        raise ValueError("invalid world shapes")
    if ua.shape != (E, horizon) or uo.shape != (E, horizon):
        raise ValueError("invalid random stream shapes")
    if rates.shape != (4,) or np.any((rates < 0) | (rates > 1)) or not np.isfinite(rates).all():
        raise ValueError("invalid outcome rates")
    profile, rho, nu = _profile_params(scenario_id, estimates)
    q_likelihood = np.asarray(q_full[profile], dtype=np.float64)
    q_utility = q_likelihood.copy()
    rows = np.arange(E)
    mapping_transition = np.full((4, 4), r14.HAZARD / 3.0, dtype=np.float64)
    np.fill_diagonal(mapping_transition, 1.0 - r14.HAZARD)
    goal_transition = np.full((4, 4), nu / 4.0, dtype=np.float64)
    goal_transition[np.arange(4), np.arange(4)] += 1.0 - nu
    offsets = np.arange(4, dtype=np.int64)
    goals_index = np.arange(4, dtype=np.int64)
    expected_cue = (offsets[:, None] + goals_index[None, :]) % 4

    memory = np.zeros((E, 4, 4), dtype=np.float64)
    pleasure = np.zeros((E, 4, 4), dtype=np.float64)
    arousal = np.zeros((E, 4, 4), dtype=np.float64)
    visits = np.zeros((E, 4, 4), dtype=np.int64)
    null_goal = np.full((E, 4), 0.25, dtype=np.float64)
    alt_joint = np.zeros((E, 4, 4), dtype=np.float64)
    alt_joint[:, 0, :] = 0.25
    cumulative_log_bf = np.zeros(E, dtype=np.float64)

    actions = np.empty((E, horizon), dtype=np.int8)
    passed_trace = np.empty((E, horizon), dtype=np.float32)
    correct_trace = np.empty((E, horizon), dtype=np.float32)
    eta_trace = np.empty((E, horizon), dtype=np.float32)
    signal_trace = np.empty((E, horizon), dtype=np.float32)
    increment_trace = np.empty((E, horizon), dtype=np.float32)
    p0_trace = np.empty((E, horizon), dtype=np.float32)
    raw_p0_trace = np.empty((E, horizon), dtype=np.float32)
    p1_trace = np.empty((E, horizon), dtype=np.float32)
    trigger_trace = np.empty((E, horizon), dtype=bool)
    k_trace = np.empty((E, horizon), dtype=np.float32)
    u_trace = np.empty((E, horizon), dtype=np.float32)
    memory_target_trace = np.empty((E, horizon), dtype=np.float32)
    posterior_correct_trace = np.empty((E, horizon), dtype=np.float32)
    expected_pass_trace = np.empty((E, horizon), dtype=np.float32)
    eta0 = float(r14.ETA0)

    for t in range(horizon):
        cue = obs[:, t]
        # Kuremoto-compatible local term and finite UCB1 bonus are computed
        # from the pre-action states.
        k_matrix = pleasure[rows, cue] * arousal[rows, cue]
        n_matrix = visits[rows, cue]
        total = n_matrix.sum(axis=1)
        u_matrix = np.empty((E, 4), dtype=np.float64)
        unseen = n_matrix == 0
        seen = ~unseen
        if np.any(seen):
            denom = np.maximum(n_matrix[seen], 1)
            total_seen = np.repeat(total, 4).reshape(E, 4)[seen]
            u_matrix[seen] = np.sqrt(2.0 * np.log(np.maximum(2.0, total_seen)) / denom)
        u_matrix[unseen] = 1.0
        scores = memory[rows, cue] + lam * k_matrix + beta * u_matrix
        action = r14.r8.comp.categorical_softmax(
            scores / float(fixed["temperature"]), ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        p0 = pleasure[rows, cue, action].copy()
        a0 = arousal[rows, cue, action].copy()
        target_for_environment = goals[:, t]
        passed = ((action == target_for_environment) & (uo[:, t] < rates[target_for_environment]))
        b = passed.astype(np.float64)

        if t == 0:
            null_prior = np.full((E, 4), 0.25, dtype=np.float64)
            alt_prior = np.zeros((E, 4, 4), dtype=np.float64)
            alt_prior[:, 0, :] = 0.25
        else:
            null_prior = null_goal @ goal_transition
            alt_prior = np.einsum("eij,ik,jl->ekl", alt_joint, mapping_transition, goal_transition)
        cue_like = np.where(cue[:, None, None] == expected_cue[None, :, :],
                            rho, (1.0 - rho) / 3.0)
        pass_if_goal = (action[:, None] == goals_index[None, :]) * q_likelihood[None, :]
        feedback_like = np.where(
            b[:, None] > 0.5, pass_if_goal,
            np.where(action[:, None] == goals_index[None, :],
                     1.0 - q_likelihood[None, :], 1.0))
        alt_cue_joint = alt_prior * cue_like
        null_cue_joint = null_prior * cue_like[:, 0, :]
        alt_cue_norm = alt_cue_joint.sum(axis=(1, 2))
        null_cue_norm = null_cue_joint.sum(axis=1)
        if np.any(alt_cue_norm <= 0) or np.any(null_cue_norm <= 0):
            raise FloatingPointError("invalid HMM cue normalization")
        alt_forecast = (alt_cue_joint * pass_if_goal[:, None, :]).sum(axis=(1, 2)) / alt_cue_norm
        null_forecast = (null_cue_joint * pass_if_goal).sum(axis=1) / null_cue_norm
        alt_forecast = np.clip(alt_forecast, 1e-6, 1.0 - 1e-6)
        null_forecast = np.clip(null_forecast, 1e-6, 1.0 - 1e-6)
        alt_unnorm = alt_prior * cue_like * feedback_like[:, None, :]
        null_unnorm = null_prior * cue_like[:, 0, :] * feedback_like
        L1 = alt_unnorm.sum(axis=(1, 2))
        L0 = null_unnorm.sum(axis=1)
        if np.any(L1 <= 0) or np.any(L0 <= 0):
            raise FloatingPointError("invalid HMM feedback normalization")
        alt_joint = alt_unnorm / L1[:, None, None]
        null_goal = null_unnorm / L0[:, None]
        log_bf_increment = np.log(L1) - np.log(L0)
        cumulative_log_bf += log_bf_increment
        signal = np.maximum(cumulative_log_bf, 0.0)
        selected_goal_mask = goals_index[None, :] == action[:, None]
        posterior_correct = (alt_joint * selected_goal_mask[:, None, :]).sum(axis=(1, 2))
        posterior_correct = np.clip(posterior_correct, 0.0, 1.0)
        calibrated_forecast = r14.apply_calibrator(alt_forecast, fixed["calibrator"])
        calibrated_forecast = np.clip(calibrated_forecast, 1e-6, 1.0 - 1e-6)
        eta = np.clip(eta0 + float(fixed["gate_gain"]) *
                      np.maximum(signal - float(fixed["alarm_threshold"]), 0.0), 0.02, 0.95)
        posterior_expected_pass = q_utility[action] * posterior_correct
        if target_mode == "expected_pass":
            memory_target = 2.0 * posterior_expected_pass - 1.0
        elif target_mode == "posterior_correctness":
            memory_target = 2.0 * posterior_correct - 1.0
        else:
            raise ValueError(f"unknown target mode {target_mode}")
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * memory_target
        pleasure[rows, cue, action] = 0.8 * p0 + 0.2 * (2.0 * b - 1.0)
        arousal[rows, cue, action] = 0.8 * a0 + 0.2 * np.abs(b - posterior_expected_pass)
        visits[rows, cue, action] += 1

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target_for_environment).astype(np.float32)
        eta_trace[:, t] = eta
        signal_trace[:, t] = signal
        increment_trace[:, t] = log_bf_increment
        p0_trace[:, t] = calibrated_forecast
        raw_p0_trace[:, t] = alt_forecast
        p1_trace[:, t] = np.clip(calibrated_forecast - r14.DELTA,
                                 r14.ALT_FLOOR, 1.0 - r14.ALT_FLOOR)
        trigger_trace[:, t] = signal > float(fixed["alarm_threshold"])
        k_trace[:, t] = k_matrix[np.arange(E), action]
        u_trace[:, t] = u_matrix[np.arange(E), action]
        memory_target_trace[:, t] = memory_target
        posterior_correct_trace[:, t] = posterior_correct
        expected_pass_trace[:, t] = posterior_expected_pass

    result = r14.summarize_cusum(
        actions, passed_trace, correct_trace, eta_trace, signal_trace,
        increment_trace, p0_trace, p1_trace, trigger_trace, raw_p0_trace)
    result["k_term_trace"] = k_trace[None, ...]
    result["ucb_bonus_trace"] = u_trace[None, ...]
    result["memory_target_trace"] = memory_target_trace[None, ...]
    result["posterior_correct_trace"] = posterior_correct_trace[None, ...]
    result["posterior_expected_pass_trace"] = expected_pass_trace[None, ...]
    return result


def result_metrics(result: dict, method: str, scenario: str, world_seed: int,
                   config: dict | None) -> tuple[list[dict], dict]:
    episodes = result["actions"].shape[1]
    rows: list[dict] = []
    episode_data: dict = {"actions": result["actions"][0].copy()}
    for ep in range(episodes):
        row = {"method": method, "scenario": scenario, "episode_id": ep,
               "world_seed": world_seed, "config": json.dumps(config or {}, sort_keys=True)}
        for key in COMMON_METRICS:
            value = result.get(key)
            if value is None:
                row[key] = ""
            else:
                row[key] = float(np.asarray(value)[0, ep])
        if "k_term_trace" in result:
            row["mean_k_term"] = float(result["k_term_trace"][0, ep].mean())
            row["mean_ucb_bonus"] = float(result["ucb_bonus_trace"][0, ep].mean())
        else:
            row["mean_k_term"] = ""
            row["mean_ucb_bonus"] = ""
        rows.append(row)
    return rows, episode_data


def run_fused_rows(method: str, lam: float, beta: float, cfg: sim.Config,
                   scenario_id: str, scenario: dict, world_seed: int,
                   fixed: dict, q_full: dict, estimates: dict,
                   rates: np.ndarray) -> tuple[list[dict], dict]:
    world = make_world(cfg, scenario, world_seed)
    result = run_fused_hmm(scenario_id, cfg, world, rates, fixed, q_full,
                           estimates, lam, beta)
    return result_metrics(result, method, scenario_id, world_seed,
                          {"lambda": lam, "beta": beta, "temperature": fixed["temperature"]})


def run_legacy_rows(method: str, cfg: sim.Config, scenario_id: str,
                    scenario: dict, world_seed: int, rates: np.ndarray,
                    config: dict) -> tuple[list[dict], dict]:
    world = make_world(cfg, scenario, world_seed)
    if method == "kuremoto_adapted_legacy":
        result = r8.run(cfg, scenario, "kuremoto_adapted", [config], world, rates)
    elif method == "ucb1_legacy":
        result = r8.run(cfg, scenario, "ucb1", [config], world, rates)
    else:
        raise ValueError(method)
    return result_metrics(result, method, scenario_id, world_seed, config)


def select_pilot(pilot_rows: list[dict]) -> dict[str, dict]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in pilot_rows:
        key = (row["method"], row["config"])
        grouped.setdefault(key, []).append(float(row["all_pass"]))
    scores: dict[str, list[tuple[float, str]]] = {}
    for (method, config_text), values in grouped.items():
        scores.setdefault(method, []).append((float(np.mean(values)), config_text))
    selected: dict[str, dict] = {}
    for method, options in scores.items():
        # Stable tie-break follows insertion order (the grid order above).
        best = max(options, key=lambda item: item[0])
        selected[method] = json.loads(best[1])
        selected[method]["pilot_macro_pass"] = best[0]
    return selected


def paired_comparisons(episode_rows: list[dict], actions: dict[str, dict[str, np.ndarray]],
                       baseline: str, methods: list[str], bootstrap: int,
                       seed_base: int) -> tuple[list[dict], list[dict]]:
    by_key = {(r["method"], r["scenario"], int(r["episode_id"])): r for r in episode_rows}
    comparison_rows: list[dict] = []
    failure_rows: list[dict] = []
    for method_index, method in enumerate(methods):
        if method == baseline:
            continue
        for metric_index, metric in enumerate(COMMON_METRICS):
            by_scene: dict[str, np.ndarray] = {}
            for sid in SCENARIOS:
                keys = [(sid, ep) for ep in range(len(actions[baseline][sid]))]
                raw_candidate = [by_key[(method, sid, ep)][metric] for sid2, ep in keys]
                raw_base = [by_key[(baseline, sid, ep)][metric] for sid2, ep in keys]
                # Legacy baselines do not produce forecast Brier or HMM eta;
                # omit those cross-family contrasts rather than coercing an
                # empty field to a number.
                if any(value == "" for value in raw_candidate + raw_base):
                    continue
                candidate = np.array([float(value) for value in raw_candidate], dtype=np.float64)
                base = np.array([float(value) for value in raw_base], dtype=np.float64)
                if not np.isfinite(candidate).all() or not np.isfinite(base).all():
                    continue
                diff = candidate - base
                by_scene[sid] = diff
                mean, lo, hi = paired_ci(diff, seed_base + method_index * 10000 + metric_index * 100 + len(by_scene), bootstrap)
                comparison_rows.append({"comparison": f"{method}_minus_{baseline}", "scenario": sid,
                                        "metric": metric, "difference": mean, "ci95_low": lo,
                                        "ci95_high": hi, "episodes": diff.size,
                                        "independent_unit": "paired episode"})
            if len(by_scene) == len(SCENARIOS):
                mean, lo, hi = macro_ci(by_scene, seed_base + 500000 + method_index * 10000 + metric_index, bootstrap)
                comparison_rows.append({"comparison": f"{method}_minus_{baseline}",
                                        "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                                        "difference": mean, "ci95_low": lo, "ci95_high": hi,
                                        "episodes": min(len(v) for v in by_scene.values()),
                                        "independent_unit": "paired episode within eight fixed scenarios"})

        candidate_actions = actions[method]
        base_actions = actions[baseline]
        for sid in SCENARIOS:
            ca, ba = candidate_actions[sid], base_actions[sid]
            goals = np.asarray(episode_rows[0].get("_unused", []))  # never used; keeps schema explicit
            # Correctness is recovered from the stored per-method episode rows.
            c_rows = [by_key[(method, sid, ep)] for ep in range(ca.shape[0])]
            b_rows = [by_key[(baseline, sid, ep)] for ep in range(ba.shape[0])]
            # The simulator uses the same world for all methods.  The row-level
            # accuracy and pass differences are the failure quantities; action
            # changes are computed directly from action traces.
            changed = (ca != ba).mean(axis=1)
            # A wrong-vs-right transition needs the hidden goal. Reconstruct it
            # from the common world so it is not inferred from the model output.
            scenario_meta = SCENARIO_RUNTIME[sid]
            cfg = SCENARIO_CONFIG[sid]
            world = make_world(cfg, scenario_meta, SCENARIO_SEEDS[sid])
            target = world[0][:, :ca.shape[1]]
            c_correct = ca == target
            b_correct = ba == target
            harm = ((~c_correct) & b_correct).mean(axis=1)
            gain = (c_correct & (~b_correct)).mean(axis=1)
            c_acc = np.array([float(r["all_accuracy"]) for r in c_rows])
            c_pass = np.array([float(r["all_pass"]) for r in c_rows])
            c_pre = np.array([float(r["pre_accuracy"]) for r in c_rows])
            c_post = np.array([float(r["post_early_accuracy"]) for r in c_rows])
            failure_values = {
                "action_changed": changed,
                "candidate_wrong_ep_right": harm,
                "candidate_right_ep_wrong": gain,
                "feedback_loss": c_acc - c_pass,
                "shift_recovery": c_post - c_pre,
            }
            for kind, values in failure_values.items():
                mean, lo, hi = paired_ci(values, seed_base + 900000 + len(failure_rows), bootstrap)
                failure_rows.append({"method": method, "scenario": sid, "failure_type": kind,
                                     "value": mean, "ci95_low": lo, "ci95_high": hi,
                                     "episodes": values.size, "independent_unit": "episode"})
        # Macro failure summaries use the same paired base worlds.
        for kind in ("action_changed", "candidate_wrong_ep_right", "candidate_right_ep_wrong",
                     "feedback_loss", "shift_recovery"):
            by_scene = {}
            for row in failure_rows:
                if row["method"] == method and row["failure_type"] == kind and row["scenario"] in SCENARIOS:
                    # Recompute arrays to avoid treating scenario means as samples.
                    sid = row["scenario"]
                    ca, ba = actions[method][sid], actions[baseline][sid]
                    cfg = SCENARIO_CONFIG[sid]
                    world = make_world(cfg, SCENARIO_RUNTIME[sid], SCENARIO_SEEDS[sid])
                    target = world[0][:, :ca.shape[1]]
                    cc, bc = ca == target, ba == target
                    if kind == "action_changed": values = (ca != ba).mean(axis=1)
                    elif kind == "candidate_wrong_ep_right": values = ((~cc) & bc).mean(axis=1)
                    elif kind == "candidate_right_ep_wrong": values = (cc & (~bc)).mean(axis=1)
                    elif kind == "feedback_loss":
                        rows_sid = [by_key[(method, sid, ep)] for ep in range(ca.shape[0])]
                        values = np.array([float(x["all_accuracy"]) - float(x["all_pass"]) for x in rows_sid])
                    else:
                        rows_sid = [by_key[(method, sid, ep)] for ep in range(ca.shape[0])]
                        values = np.array([float(x["post_early_accuracy"]) - float(x["pre_accuracy"]) for x in rows_sid])
                    by_scene[sid] = values
            if len(by_scene) == len(SCENARIOS):
                mean, lo, hi = macro_ci(by_scene, seed_base + 950000 + len(failure_rows), bootstrap)
                failure_rows.append({"method": method, "scenario": "EQUAL_WEIGHT_MACRO",
                                     "failure_type": kind, "value": mean, "ci95_low": lo,
                                     "ci95_high": hi, "episodes": min(len(x) for x in by_scene.values()),
                                     "independent_unit": "episode within eight fixed scenarios"})
    return comparison_rows, failure_rows


# These globals are filled by main before paired failure diagnostics. Keeping
# them explicit makes the source of hidden targets and seeds auditable.
SCENARIO_RUNTIME: dict[str, dict] = {}
SCENARIO_CONFIG: dict[str, sim.Config] = {}
SCENARIO_SEEDS: dict[str, int] = {}


def render_analysis(out: Path, selected: dict, comparison_rows: list[dict],
                    failure_rows: list[dict], eval_rows: list[dict], metadata: dict) -> None:
    macro = [r for r in eval_rows if r["scenario"] == "EQUAL_WEIGHT_MACRO"]
    # eval_rows does not contain macro rows; compute them directly here.
    methods = list(dict.fromkeys(r["method"] for r in eval_rows))
    lines = [
        "# Round 26 结果：Expected-pass 与 Kuremoto/UCB 融合",
        "",
        "本轮冻结 Round 25 的 HMM 校准、q、阈值、gate 和 temperature；融合系数只在独立 pilot world 选择。所有 evaluation 方法使用同一组目标、cue、动作随机数和结果随机数。通过率是当前合成环境的 episode 指标，不是自然语言质量。",
        "",
        "## 选中的融合系数",
        "",
        "| 方法 | lambda | beta | pilot 八情景平均通过率 |",
        "|---|---:|---:|---:|",
    ]
    for method in ("expected_pass", "kuremoto_fusion", "ucb_fusion", "kuremoto_ucb_fusion"):
        cfg = selected[method]
        lines.append(f"| {method} | {cfg.get('lambda', 0):.4g} | {cfg.get('beta', 0):.4g} | {cfg.get('pilot_macro_pass', 0):.6f} |")
    lines += [
        "",
        "## Evaluation 全程通过率",
        "",
        "| 方法 | 八情景等权平均 |",
        "|---|---:|",
    ]
    for method in methods:
        values = [float(r["all_pass"]) for r in eval_rows if r["method"] == method]
        lines.append(f"| {method} | {np.mean(values)*100:.4f}% |")
    lines += ["", "## 相对 expected-pass 的配对差", "", "| 方法 | 指标 | 八情景差 | 95% CI |", "|---|---|---:|---:|"]
    for method in methods:
        if method == "expected_pass":
            continue
        for metric in ("all_pass", "all_accuracy", "post_early_accuracy", "brier"):
            rows = [r for r in comparison_rows if r["comparison"] == f"{method}_minus_expected_pass" and r["scenario"] == "EQUAL_WEIGHT_MACRO" and r["metric"] == metric]
            if rows:
                r = rows[0]
                scale = 100.0 if metric != "brier" else 1.0
                lines.append(f"| {method} | {metric} | {float(r['difference'])*scale:+.4f} | [{float(r['ci95_low'])*scale:+.4f}, {float(r['ci95_high'])*scale:+.4f}] |")
    lines += ["", "## 失败类型诊断（相对 expected-pass 的动作轨迹）", "", "| 方法 | 类型 | 八情景平均 | 95% CI |", "|---|---|---:|---:|"]
    for method in methods:
        if method == "expected_pass":
            continue
        for kind in ("action_changed", "candidate_wrong_ep_right", "candidate_right_ep_wrong", "feedback_loss", "shift_recovery"):
            rows = [r for r in failure_rows if r["method"] == method and r["scenario"] == "EQUAL_WEIGHT_MACRO" and r["failure_type"] == kind]
            if rows:
                r = rows[0]
                lines.append(f"| {method} | {kind} | {float(r['value'])*100:.4f} | [{float(r['ci95_low'])*100:.4f}, {float(r['ci95_high'])*100:.4f}] |")
    lines += [
        "",
        "## 如何解释",
        "",
        "`candidate_wrong_ep_right` 是融合改变动作后变错的比例；`candidate_right_ep_wrong` 是改变动作后变对的比例。前者大于后者时，主要失败模式是过度探索/局部门控；两者接近但通过率下降时，应检查结果噪声和 q-aware utility；只在切换窗口改善时，结论应限定为切换恢复，而不能写成全局提升。",
        "",
        "完整逐情景结果、episode 配对差、动作 exposure、系数和代码哈希见本目录 CSV 与 `metadata.json`。",
        "",
        f"运行状态：`{metadata['status']}`；evaluation episodes/情景：`{metadata['evaluation_episodes']}`；bootstrap：`{metadata['bootstrap_reps']}`。",
    ]
    (out / "ROUND26_RESULTS_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pilot-episodes", type=int, default=512)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    if min(args.pilot_episodes, args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("episodes must be >=2 and bootstrap >=100")
    r24_meta, r25_meta, r8_meta, r18_estimates, _ = load_sources()
    fixed, q_full, estimates, extra = load_frozen_configuration(r24_meta, r25_meta, r8_meta, r18_estimates)
    scenarios = r14.r12.scenario_map()
    historical = sim.load_historical_proxy()
    proxy = np.array([historical["counts"][name]["rate"] for name in sim.OPERATIONS], dtype=np.float64)
    # Use Round-25 evaluation worlds as the common evaluation worlds; pilot
    # worlds are disjoint deterministic seeds obtained by a fixed offset.
    r25_worlds = r25_meta["world_seeds"]
    eval_world_seeds = {sid: int(r25_worlds[sid]) for sid in SCENARIOS}
    pilot_world_seeds = {sid: int(r25_worlds[sid]) + 1000003 for sid in SCENARIOS}
    cfg_pilot = sim.Config(episodes=args.pilot_episodes, horizon=120, seed=PILOT_SEED)
    cfg_eval = sim.Config(episodes=args.evaluation_episodes, horizon=120, seed=EVALUATION_SEED)
    global SCENARIO_RUNTIME, SCENARIO_CONFIG, SCENARIO_SEEDS
    SCENARIO_RUNTIME = scenarios
    SCENARIO_CONFIG = {sid: cfg_eval for sid in SCENARIOS}
    SCENARIO_SEEDS = eval_world_seeds
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "round26_design_snapshot.md").write_text(
        (ROOT / "ROUND26_FUSION_DESIGN.md").read_text(encoding="utf-8"), encoding="utf-8")
    status_path = args.out / "status.json"
    status_path.write_text(json.dumps({"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")

    # Pilot expected-pass, one-way fusions, and the full two-way grid.
    pilot_specs: list[tuple[str, float, float]] = [("expected_pass", 0.0, 0.0)]
    pilot_specs += [("kuremoto_fusion", x, 0.0) for x in FUSION_LAMBDAS]
    pilot_specs += [("ucb_fusion", 0.0, x) for x in FUSION_BETAS]
    pilot_specs += [("kuremoto_ucb_fusion", x, y) for x in FUSION_LAMBDAS for y in FUSION_BETAS]
    pilot_rows: list[dict] = []
    print(f"ROUND26 pilot start: {len(pilot_specs)} configs x {len(SCENARIOS)} scenarios", flush=True)
    for method, lam, beta in pilot_specs:
        for sid in SCENARIOS:
            scenario = scenarios[sid]
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4, dtype=np.float64)
            rows, _ = run_fused_rows(method, lam, beta, cfg_pilot, sid, scenario,
                                     pilot_world_seeds[sid], fixed, q_full, estimates, rates)
            pilot_rows.extend(rows)
        print(f"ROUND26 pilot complete {method} lambda={lam} beta={beta}", flush=True)
    write_csv(args.out / "pilot_episode_metrics.csv", pilot_rows)
    selected = select_pilot(pilot_rows)
    # Expected-pass is deliberately fixed; pilot score is kept only as a
    # diagnostic and does not change Round-25's frozen parameters.
    selected["expected_pass"]["lambda"] = 0.0
    selected["expected_pass"]["beta"] = 0.0
    (args.out / "selected_fusion_parameters.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    methods = ["expected_pass", "kuremoto_fusion", "ucb_fusion", "kuremoto_ucb_fusion",
               "kuremoto_adapted_legacy", "ucb1_legacy"]
    legacy = extra["legacy"]
    eval_rows: list[dict] = []
    actions: dict[str, dict[str, np.ndarray]] = {method: {} for method in methods}
    print("ROUND26 evaluation start", flush=True)
    for method in methods:
        for sid in SCENARIOS:
            scenario = scenarios[sid]
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4, dtype=np.float64)
            if method in ("expected_pass", "kuremoto_fusion", "ucb_fusion", "kuremoto_ucb_fusion"):
                cfg = selected[method]
                rows, data = run_fused_rows(method, float(cfg.get("lambda", 0.0)),
                                            float(cfg.get("beta", 0.0)), cfg_eval, sid,
                                            scenario, eval_world_seeds[sid], fixed,
                                            q_full, estimates, rates)
            elif method == "kuremoto_adapted_legacy":
                rows, data = run_legacy_rows(method, cfg_eval, sid, scenario,
                                             eval_world_seeds[sid], rates,
                                             legacy["kuremoto_adapted"])
            else:
                rows, data = run_legacy_rows(method, cfg_eval, sid, scenario,
                                             eval_world_seeds[sid], rates,
                                             legacy["ucb1"])
            eval_rows.extend(rows)
            actions[method][sid] = data["actions"]
        print(f"ROUND26 evaluation complete {method}", flush=True)
    write_csv(args.out / "evaluation_episode_metrics.csv", eval_rows)
    for method in methods:
        np.savez_compressed(args.out / f"actions_{method}.npz", **{
            sid.replace("-", "_"): actions[method][sid] for sid in SCENARIOS})

    comparison_rows, failure_rows = paired_comparisons(
        eval_rows, actions, "expected_pass", methods, args.bootstrap, 2026120611)
    write_csv(args.out / "evaluation_paired_comparisons.csv", comparison_rows)
    write_csv(args.out / "evaluation_failure_diagnostics.csv", failure_rows)

    eval_summary: list[dict] = []
    for method in methods:
        for sid in SCENARIOS:
            rows = [r for r in eval_rows if r["method"] == method and r["scenario"] == sid]
            out = {"method": method, "scenario": sid,
                   "episodes": len(rows)}
            for metric in COMMON_METRICS:
                vals = [float(r[metric]) for r in rows if r[metric] != ""]
                out[metric] = float(np.mean(vals)) if vals else ""
            eval_summary.append(out)
    write_csv(args.out / "evaluation_metrics.csv", eval_summary)
    metadata = {
        "round": 26, "title": "Controlled expected-pass Kuremoto/UCB fusion comparison",
        "status": "complete", "pilot_episodes": args.pilot_episodes,
        "evaluation_episodes": args.evaluation_episodes, "bootstrap_reps": args.bootstrap,
        "pilot_seed": PILOT_SEED + args.seed_offset, "evaluation_seed": EVALUATION_SEED + args.seed_offset,
        "pilot_world_seeds": pilot_world_seeds, "evaluation_world_seeds": eval_world_seeds,
        "scenarios": scenarios, "selected_fusion_parameters": selected,
        "fixed_calibration": fixed, "legacy_parameters": legacy,
        "source_artifacts": extra["sources"],
        "q_source": str((ROUND24_ROOT / "q_factorial_maps.json").relative_to(ROOT)),
        "runner_sha256": sha256_file(Path(__file__)),
        "design_sha256": sha256_file(ROOT / "ROUND26_FUSION_DESIGN.md"),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "independent_unit": "episode; macro bootstrap pairs the two outcome modes within each base world",
        "common_random_numbers": True,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    render_analysis(args.out, selected, comparison_rows, failure_rows, eval_summary, metadata)
    status_path.write_text(json.dumps({"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    print(json.dumps({"state": "complete", "out": str(args.out), "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
