#!/usr/bin/env python3
"""Round 24: factorially separate q's HMM-likelihood and utility pathways."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import round14_calibrated_predictive_cusum as r14
import round16_generalized_cusum as r16
import round19_qaware_memory_update as r19
import round8_gated_memory as r8

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "run_20261129_round24_q_pathway_factorial"
STAGE_SEEDS = {
    "forecast_calibration": 2026120501,
    "threshold_calibration": 2026120502,
    "rate_calibration": 2026120503,
    "dev": 2026120504,
    "evaluation": 2026120505,
}
STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
CALL_COUNTS = {k: 0 for k in STAGE_SEEDS}
HMM_STEP_DIAGNOSTICS: list[dict] = []
ESTIMATED_PARAMETER_MAP: dict[str, dict] = {}
TARGET_Q_MAP: dict[str, dict[str, list[float]]] = {}
UTILITY_Q_MAP: dict[str, dict[str, list[float]]] = {}
BRANCH_METADATA: dict[str, dict] = {}
UPDATE_RULE = "Lfull_Ufull"
ROUND23_Q_FILE = ROOT / "run_20261129_round23_noisy_q_split_replication" / "target_q_estimates.json"
ROUND18_PARAMETER_FILE = ROOT / "run_20261129_round18_estimated_parameter_hmm" / "parameter_calibration" / "parameter_estimates.json"
ROUND18_SEQUENCE_FILE = ROOT / "run_20261129_round18_estimated_parameter_hmm" / "parameter_calibration" / "parameter_calibration_sequences.csv"
NOISY_PROXY_PROFILE = "stationary_noisy__historical_sft_proxy"
Q_SAMPLE_SIZES = (32,)
Q_RESAMPLE_SEEDS = tuple(range(2026120411, 2026120421))
ACTION_EXPOSURE_DIAGNOSTICS: list[dict] = []
STABLE_SCENARIO_ORDER = (
    "stationary_clean__ideal_correct",
    "stationary_clean__historical_sft_proxy",
    "stationary_noisy__ideal_correct",
    "stationary_noisy__historical_sft_proxy",
)
ALL_SCENARIO_ORDER = STABLE_SCENARIO_ORDER + (
    "mid_episode_mapping_shift__ideal_correct",
    "mid_episode_mapping_shift__historical_sft_proxy",
    "mid_episode_shift_noisy__ideal_correct",
    "mid_episode_shift_noisy__historical_sft_proxy",
)
METRICS = ("all_pass", "all_accuracy", "immediate_pass",
           "post_early_pass", "post_late_pass", "brier")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def relabel_hmm_step_metrics(path: Path) -> None:
    """Rename generic CUSUM columns to their exact HMM forecast semantics."""
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rename = {
        "mean_null_probability": "mean_hmm_alt_calibrated_forecast",
        "mean_raw_probability": "mean_hmm_alt_raw_forecast",
        "mean_alt_probability": "mean_hmm_null_forecast",
        "mean_llr_increment": "mean_hmm_log_bf_increment",
        "mean_signal": "mean_hmm_clipped_cumulative_log_bf",
    }
    updated = []
    for row in rows:
        if row.get("method") == "page_predictive_cusum":
            for old, new in rename.items():
                row[new] = row.pop(old, "")
        updated.append(row)
    write_csv(path, updated)


def write_round16_branch_diagnostics(out: Path) -> None:
    """Persist per-step/per-episode traces collected by the Round-16 runner."""
    write_csv(out / "round16_alternative_step_diagnostics.csv", r16.STEP_DIAGNOSTICS)
    evaluation = candidate_episode_rows(out, "evaluation")
    enriched = []
    for row in r16.EPISODE_DIAGNOSTICS:
        if row["stage"] == "evaluation":
            key = (row["scenario"], int(row["episode_id"]))
            if key not in evaluation:
                raise ValueError(f"missing evaluation episode for Round-16 diagnostic {key}")
            metrics = evaluation[key]
            row = {**row, "all_pass": float(metrics["all_pass"]),
                   "all_accuracy": float(metrics["all_accuracy"]),
                   "mean_eta": float(metrics["mean_eta"]),
                   "brier": float(metrics["brier"]),
                   "episode_any_trigger": metrics["episode_any_trigger"]}
        enriched.append(row)
    write_csv(out / "round16_alternative_episode_diagnostics.csv", enriched)


def scenario_parameters(cfg) -> tuple[str, dict]:
    """Return the frozen Round-18 stable-only MAP-EM estimates for this profile."""
    stage = STAGE_BY_SEED.get(int(cfg.seed))
    if stage is None:
        raise ValueError(f"unrecognized Round-18 stage seed {cfg.seed}")
    if stage in ("forecast_calibration", "threshold_calibration"):
        ids = STABLE_SCENARIO_ORDER
    else:
        ids = ALL_SCENARIO_ORDER
    ix = CALL_COUNTS[stage]
    if ix >= len(ids):
        raise RuntimeError(f"too many scenario calls in stage {stage}")
    CALL_COUNTS[stage] += 1
    sid = ids[ix]
    profile = stable_profile_id(sid)
    if profile not in ESTIMATED_PARAMETER_MAP:
        raise ValueError(f"no frozen Round-18 estimate for profile {profile} (scenario {sid})")
    params = ESTIMATED_PARAMETER_MAP[profile]
    return sid, {"rho": float(params["rho"]), "nu": float(params["nu"]),
                 "parameter_source": "frozen_round18_stable_only_map_em"}


def stable_profile_id(scenario_id: str) -> str:
    """Map only sensor/feedback calibration strata, never drift labels."""
    mode = scenario_id.split("__", 1)[1]
    if scenario_id.startswith(("stationary_clean__", "mid_episode_mapping_shift__")):
        quality = "stationary_clean"
    elif scenario_id.startswith(("stationary_noisy__", "mid_episode_shift_noisy__")):
        quality = "stationary_noisy"
    else:
        raise ValueError(f"unknown calibration profile id: {scenario_id}")
    return f"{quality}__{mode}"












def run_structured_hmm(cfg, world, rates: np.ndarray, alarm_threshold: float,
                       gate_gain: float = r14.GATE_GAIN,
                       calibrator: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """Compare a static map HMM against a hazard-switching cyclic-map HMM."""
    if not np.isfinite(alarm_threshold) or alarm_threshold < 0:
        raise ValueError("alarm threshold must be finite and nonnegative")
    if not np.isfinite(gate_gain) or gate_gain < 0:
        raise ValueError("gate gain must be finite and nonnegative")
    sid, env_params = scenario_parameters(cfg)
    rho, nu = env_params["rho"], env_params["nu"]
    profile = stable_profile_id(sid)
    if (UPDATE_RULE not in TARGET_Q_MAP or profile not in TARGET_Q_MAP[UPDATE_RULE]
            or UPDATE_RULE not in UTILITY_Q_MAP or profile not in UTILITY_Q_MAP[UPDATE_RULE]):
        raise ValueError(f"missing q maps for branch={UPDATE_RULE}, profile={profile}")
    likelihood_rates = np.asarray(TARGET_Q_MAP[UPDATE_RULE][profile], dtype=np.float64)
    utility_rates = np.asarray(UTILITY_Q_MAP[UPDATE_RULE][profile], dtype=np.float64)
    goals, obs, _, ua, uo = world
    E, Tn = cfg.episodes, cfg.horizon
    if goals.shape != (E, Tn + 1) or obs.shape != (E, Tn + 1):
        raise ValueError("invalid world tensor shape")
    if ua.shape != (E, Tn) or uo.shape != (E, Tn):
        raise ValueError("invalid random-number tensor shape")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("feedback q vector must contain four probabilities")
    for q_name, q_vector in (("likelihood", likelihood_rates), ("utility", utility_rates)):
        if q_vector.shape != (4,) or not np.isfinite(q_vector).all() or np.any((q_vector <= 0) | (q_vector > 1)):
            raise ValueError(f"{q_name} q vector must contain four probabilities in (0,1]")
    if not 0.0 < rho <= 1.0 or not 0.0 <= nu <= 1.0:
        raise ValueError("invalid oracle environment parameters")

    rows = np.arange(E)
    mapping_transition = np.full((4, 4), r14.HAZARD / 3.0, dtype=np.float64)
    np.fill_diagonal(mapping_transition, 1.0 - r14.HAZARD)
    goal_transition = np.full((4, 4), nu / 4.0, dtype=np.float64)
    goal_transition[np.arange(4), np.arange(4)] += 1.0 - nu
    offsets = np.arange(4, dtype=np.int64)
    goals_index = np.arange(4, dtype=np.int64)
    expected_cue = (offsets[:, None] + goals_index[None, :]) % 4

    memory = np.zeros((E, 4, 4), dtype=np.float64)
    null_goal = np.full((E, 4), 0.25, dtype=np.float64)
    alt_joint = np.zeros((E, 4, 4), dtype=np.float64)
    alt_joint[:, 0, :] = 0.25
    cumulative_log_bf = np.zeros(E, dtype=np.float64)

    actions = np.empty((E, Tn), dtype=np.int8)
    passed_trace = np.empty((E, Tn), dtype=np.float32)
    correct_trace = np.empty((E, Tn), dtype=np.float32)
    eta_trace = np.empty((E, Tn), dtype=np.float32)
    signal_trace = np.empty((E, Tn), dtype=np.float32)
    increment_trace = np.empty((E, Tn), dtype=np.float32)
    cumulative_log_bf_trace = np.empty((E, Tn), dtype=np.float32)
    posterior_correct_trace = np.empty((E, Tn), dtype=np.float32)
    memory_target_trace = np.empty((E, Tn), dtype=np.float32)
    action_reliability_trace = np.empty((E, Tn), dtype=np.float32)
    posterior_expected_pass_trace = np.empty((E, Tn), dtype=np.float32)
    raw_alt_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    calibrated_alt_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    null_forecast_trace = np.empty((E, Tn), dtype=np.float32)
    map1_posterior_trace = np.empty((E, Tn), dtype=np.float32)
    trigger_trace = np.empty((E, Tn), dtype=bool)
    alt_likelihood_trace = np.empty((E, Tn), dtype=np.float32)
    null_likelihood_trace = np.empty((E, Tn), dtype=np.float32)

    for t in range(Tn):
        cue = obs[:, t]
        action = r14.r8.comp.categorical_softmax(
            memory[rows, cue] / r14.TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        # Environment interface creates feedback from hidden goals. The detector
        # computations below receive only cue, selected action, and b.
        target_for_environment = goals[:, t]
        passed = ((action == target_for_environment) &
                  (uo[:, t] < rates[target_for_environment]))
        b = passed.astype(np.float64)

        if t == 0:
            null_prior = np.full((E, 4), 0.25, dtype=np.float64)
            alt_prior = np.zeros((E, 4, 4), dtype=np.float64)
            alt_prior[:, 0, :] = 0.25
        else:
            null_prior = null_goal @ goal_transition
            alt_prior = np.einsum("eij,ik,jl->ekl", alt_joint,
                                  mapping_transition, goal_transition)
        cue_like = np.where(cue[:, None, None] == expected_cue[None, :, :],
                            rho, (1.0 - rho) / 3.0)
        pass_if_goal = (action[:, None] == goals_index[None, :]) * likelihood_rates[None, :]
        feedback_like = np.where(
            b[:, None] > 0.5, pass_if_goal,
            np.where(action[:, None] == goals_index[None, :],
                     1.0 - likelihood_rates[None, :], 1.0))

        # Forecast pass probability conditional on observed cue/action, before b.
        alt_cue_joint = alt_prior * cue_like
        null_cue_joint = null_prior * cue_like[:, 0, :]
        alt_cue_norm = alt_cue_joint.sum(axis=(1, 2))
        null_cue_norm = null_cue_joint.sum(axis=1)
        if (np.any(~np.isfinite(alt_cue_norm)) or np.any(alt_cue_norm <= 0.0)
                or np.any(~np.isfinite(null_cue_norm)) or np.any(null_cue_norm <= 0.0)):
            raise FloatingPointError(f"invalid cue predictive normalization at t={t}")
        alt_forecast = (alt_cue_joint * pass_if_goal[:, None, :]).sum(axis=(1, 2)) / alt_cue_norm
        null_forecast = (null_cue_joint * pass_if_goal).sum(axis=1) / null_cue_norm
        alt_forecast = np.clip(alt_forecast, 1e-6, 1.0 - 1e-6)
        null_forecast = np.clip(null_forecast, 1e-6, 1.0 - 1e-6)

        # Conditional likelihoods for the observed cue-feedback pair.
        alt_unnorm = alt_prior * cue_like * feedback_like[:, None, :]
        null_unnorm = null_prior * cue_like[:, 0, :] * feedback_like
        L1 = alt_unnorm.sum(axis=(1, 2))
        L0 = null_unnorm.sum(axis=1)
        if (np.any(~np.isfinite(L1)) or np.any(L1 <= 0.0)
                or np.any(~np.isfinite(L0)) or np.any(L0 <= 0.0)):
            raise FloatingPointError(f"invalid HMM emission likelihood at t={t}")
        alt_joint = alt_unnorm / L1[:, None, None]
        null_goal = null_unnorm / L0[:, None]
        log_bf_increment = np.log(L1) - np.log(L0)
        cumulative_log_bf += log_bf_increment
        signal = np.maximum(cumulative_log_bf, 0.0)
        map1_posterior = alt_joint[:, 1:, :].sum(axis=(1, 2))
        selected_goal_mask = (goals_index[None, :] == action[:, None])
        posterior_correct = (alt_joint * selected_goal_mask[:, None, :]).sum(axis=(1, 2))
        if (np.any(~np.isfinite(posterior_correct))
                or np.any(posterior_correct < -1e-12)
                or np.any(posterior_correct > 1.0 + 1e-12)):
            raise FloatingPointError(
                f"invalid posterior action-correctness probability at t={t}: "
                f"range=({np.nanmin(posterior_correct)}, {np.nanmax(posterior_correct)}), "
                f"alt_joint_norm_range=({np.nanmin(alt_joint.sum(axis=(1,2)))}, "
                f"{np.nanmax(alt_joint.sum(axis=(1,2)))}), "
                f"mask_shape={selected_goal_mask.shape}, joint_shape={alt_joint.shape}, "
                f"mask_counts={selected_goal_mask.sum(axis=1)[:4].tolist()}")
        posterior_correct = np.clip(posterior_correct, 0.0, 1.0)

        # Platt is retained for forecast-quality reporting only. The structural
        # log Bayes factor uses the generative likelihoods L1/L0 unchanged.
        calibrated_forecast = (alt_forecast if calibrator is None else
                               r14.apply_calibrator(alt_forecast, calibrator))
        calibrated_forecast = np.clip(calibrated_forecast, 1e-6, 1.0 - 1e-6)

        eta = np.clip(r14.ETA0 + gate_gain * np.maximum(signal - alarm_threshold, 0.0),
                      0.02, 0.95)
        action_reliability = utility_rates[action]
        posterior_expected_pass = action_reliability * posterior_correct
        if UPDATE_RULE in TARGET_Q_MAP and UPDATE_RULE in UTILITY_Q_MAP:
            memory_target = 2.0 * posterior_expected_pass - 1.0
        else:
            raise ValueError(f"unknown Round-22 q calibration branch: {UPDATE_RULE}")
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * memory_target

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target_for_environment).astype(np.float32)
        eta_trace[:, t] = eta
        signal_trace[:, t] = signal
        increment_trace[:, t] = log_bf_increment
        cumulative_log_bf_trace[:, t] = cumulative_log_bf
        posterior_correct_trace[:, t] = posterior_correct
        memory_target_trace[:, t] = memory_target
        action_reliability_trace[:, t] = action_reliability
        posterior_expected_pass_trace[:, t] = posterior_expected_pass
        raw_alt_forecast_trace[:, t] = alt_forecast
        calibrated_alt_forecast_trace[:, t] = calibrated_forecast
        null_forecast_trace[:, t] = null_forecast
        map1_posterior_trace[:, t] = map1_posterior
        trigger_trace[:, t] = signal > alarm_threshold
        alt_likelihood_trace[:, t] = L1
        null_likelihood_trace[:, t] = L0

    result = r14.summarize_cusum(
        actions, passed_trace, correct_trace, eta_trace, signal_trace,
        increment_trace, calibrated_alt_forecast_trace, null_forecast_trace,
        trigger_trace, raw_alt_forecast_trace)
    # Preserve explicit diagnostics for an auditable per-episode/per-step trace.
    result["map1_posterior_trace"] = map1_posterior_trace[None, ...]
    result["alt_likelihood_trace"] = alt_likelihood_trace[None, ...]
    result["null_likelihood_trace"] = null_likelihood_trace[None, ...]
    result["cumulative_log_bf_trace"] = cumulative_log_bf_trace[None, ...]
    result["posterior_correct_trace"] = posterior_correct_trace[None, ...]
    result["memory_target_trace"] = memory_target_trace[None, ...]
    result["action_reliability_trace"] = action_reliability_trace[None, ...]
    result["posterior_expected_pass_trace"] = posterior_expected_pass_trace[None, ...]
    stage = STAGE_BY_SEED[int(cfg.seed)]
    if stage in ("dev", "evaluation"):
        for cue_value in range(4):
            cue_rows = obs[:, :Tn] == cue_value
            for action_value in range(4):
                selected = cue_rows & (actions == action_value)
                action_mask = actions == action_value
                count = int(selected.sum())
                action_count = int(action_mask.sum())
                correct_count = int((correct_trace[action_mask] > 0.5).sum()) if action_count else 0
                pass_count = int((passed_trace[action_mask] > 0.5).sum()) if action_count else 0
                cue_action_count = count
                cue_action_correct = int((correct_trace[selected] > 0.5).sum()) if cue_action_count else 0
                cue_action_pass = int((passed_trace[selected] > 0.5).sum()) if cue_action_count else 0
                ACTION_EXPOSURE_DIAGNOSTICS.append({
                    "stage": stage, "scenario": sid, "cue": cue_value,
                    "action": action_value, "episodes": E, "horizon": Tn,
                    "cue_action_visits": cue_action_count,
                    "cue_action_correct": cue_action_correct,
                    "cue_action_pass": cue_action_pass,
                    "cue_action_accuracy": cue_action_correct / cue_action_count if cue_action_count else "",
                    "cue_action_pass_rate": cue_action_pass / cue_action_count if cue_action_count else "",
                    "action_visits_all_cues": action_count,
                    "action_correct_all_cues": correct_count,
                    "action_pass_all_cues": pass_count,
                    "action_accuracy": correct_count / action_count if action_count else "",
                    "action_pass_rate": pass_count / action_count if action_count else "",
                    "q_likelihood_for_action": float(likelihood_rates[action_value]),
                    "q_utility_for_action": float(utility_rates[action_value]),
                    "q_hat_for_action": float(utility_rates[action_value]),
                    "posterior_correctness_mean": float(posterior_correct_trace[action_mask].mean()) if action_count else "",
                    "posterior_expected_pass_mean": float(posterior_expected_pass_trace[action_mask].mean()) if action_count else "",
                    "memory_target_mean": float(memory_target_trace[action_mask].mean()) if action_count else "",
                    "eta_mean_for_action": float(eta_trace[action_mask].mean()) if action_count else "",
                })
    if stage in ("dev", "evaluation"):
        for t in range(Tn):
            HMM_STEP_DIAGNOSTICS.append({
                "stage": stage, "scenario": sid, "t": t,
                "episodes": E,
                "mean_pass": float(passed_trace[:, t].mean()),
                "mean_action_accuracy": float(correct_trace[:, t].mean()),
                "mean_eta": float(eta_trace[:, t].mean()),
                "mean_step_log_bf": float(increment_trace[:, t].mean()),
                "mean_cumulative_log_bf": float(cumulative_log_bf_trace[:, t].mean()),
                "mean_clipped_alarm_score": float(signal_trace[:, t].mean()),
                "mean_alt_raw_forecast": float(raw_alt_forecast_trace[:, t].mean()),
                "mean_alt_calibrated_forecast": float(calibrated_alt_forecast_trace[:, t].mean()),
                "mean_null_forecast": float(null_forecast_trace[:, t].mean()),
                "mean_posterior_nonzero_mapping": float(map1_posterior_trace[:, t].mean()),
                "mean_q_likelihood_for_selected_action": float(likelihood_rates[actions[:, t]].mean()),
                "mean_q_utility_for_selected_action": float(utility_rates[actions[:, t]].mean()),
                "mean_action_reliability": float(action_reliability_trace[:, t].mean()),
                "mean_posterior_expected_pass": float(posterior_expected_pass_trace[:, t].mean()),
                "mean_posterior_action_correct": float(posterior_correct_trace[:, t].mean()),
                "mean_memory_target": float(memory_target_trace[:, t].mean()),
                "mean_log_alt_likelihood": float(np.log(alt_likelihood_trace[:, t]).mean()),
                "mean_log_null_likelihood": float(np.log(null_likelihood_trace[:, t]).mean()),
                "trigger_fraction": float(trigger_trace[:, t].mean()),
                "threshold": float(alarm_threshold),
            })
    return result




def run_branch(out: Path, args, branch: str) -> None:
    global UPDATE_RULE
    old_argv, old_seeds, old_runner = sys.argv, r14.STAGE_SEEDS, r14.run_page_bf_cusum
    old_r16_seeds, old_r16_by_seed, old_r16_calls = r16.STAGE_SEEDS, r16.STAGE_BY_SEED, r16.CAPTURE_CALLS
    old_r16_declines = r16.DECLINES
    old_r16_step_diagnostics = r16.STEP_DIAGNOSTICS
    old_r16_episode_diagnostics = r16.EPISODE_DIAGNOSTICS
    old_update_rule = UPDATE_RULE
    old_action_diagnostics = ACTION_EXPOSURE_DIAGNOSTICS
    ACTION_EXPOSURE_DIAGNOSTICS.clear()
    r14.STAGE_SEEDS = STAGE_SEEDS.copy()
    if branch in TARGET_Q_MAP:
        r14.run_page_bf_cusum = run_structured_hmm
        UPDATE_RULE = branch
    else:
        raise ValueError(branch)
    HMM_STEP_DIAGNOSTICS.clear()
    for k in CALL_COUNTS:
        CALL_COUNTS[k] = 0
    sys.argv = [
        "round14_calibrated_predictive_cusum.py", "--out", str(out),
        "--forecast-calibration-episodes", str(args.forecast_calibration_episodes),
        "--threshold-calibration-episodes", str(args.threshold_calibration_episodes),
        "--rate-calibration-episodes", str(args.rate_calibration_episodes),
        "--dev-episodes", str(args.dev_episodes),
        "--evaluation-episodes", str(args.evaluation_episodes),
        "--bootstrap", str(args.bootstrap),
    ]
    try:
        r14.main()
        if branch in TARGET_Q_MAP:
            expected = {
                "forecast_calibration": len(STABLE_SCENARIO_ORDER),
                "threshold_calibration": len(STABLE_SCENARIO_ORDER),
                "rate_calibration": len(ALL_SCENARIO_ORDER),
                "dev": len(ALL_SCENARIO_ORDER),
                "evaluation": len(ALL_SCENARIO_ORDER),
            }
            if CALL_COUNTS != expected:
                raise RuntimeError(f"HMM scenario schedule mismatch: {CALL_COUNTS} != {expected}")
            write_csv(out / "hmm_step_diagnostics.csv", HMM_STEP_DIAGNOSTICS)
            for stage in ("dev", "evaluation"):
                write_csv(out / f"{stage}_action_exposure.csv",
                          [row for row in ACTION_EXPOSURE_DIAGNOSTICS if row["stage"] == stage])
            for stage in ("dev", "evaluation"):
                relabel_hmm_step_metrics(out / f"{stage}_step_metrics.csv")
    finally:
        sys.argv = old_argv
        r14.STAGE_SEEDS = old_seeds
        r14.run_page_bf_cusum = old_runner
        r16.STAGE_SEEDS, r16.STAGE_BY_SEED, r16.CAPTURE_CALLS = (
            old_r16_seeds, old_r16_by_seed, old_r16_calls)
        r16.DECLINES = old_r16_declines
        r16.STEP_DIAGNOSTICS = old_r16_step_diagnostics
        r16.EPISODE_DIAGNOSTICS = old_r16_episode_diagnostics
        ACTION_EXPOSURE_DIAGNOSTICS[:] = old_action_diagnostics
        UPDATE_RULE = old_update_rule


def annotate_branch(out: Path, branch: str) -> None:
    meta_path = out / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["round"] = 24
    spec = BRANCH_METADATA[branch]
    meta["title"] = f"q pathway factorial: likelihood={spec['likelihood_level']}, utility={spec['utility_level']}"
    meta["round24_branch"] = branch
    meta["round24_factors"] = spec
    meta["round24_parameter_source"] = "Frozen Round-23 q MAP-EM estimates: one full n=512 map and ten q32 maps; rho/nu are fixed from Round 18. No validation truth enters controller inputs."
    meta["round24_likelihood_q_by_profile"] = TARGET_Q_MAP[branch]
    meta["round24_utility_q_by_profile"] = UTILITY_Q_MAP[branch]
    meta["round24_update_rule"] = "HMM feedback likelihood and Bayes factor use q_L; memory target is 2*(q_U[action]*posterior_correct_L)-1."
    meta["round24_calibration_scope"] = "Each factor arm runs the same forecast/threshold/rate calibration pipeline; reported factor effects include downstream recalibration."
    meta["round24_stage_base_seeds"] = STAGE_SEEDS
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    selected_path = out / "selected_parameters.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    selected["round24_branch"] = branch
    selected["round24_factors"] = spec
    selected["round24_likelihood_q_by_profile"] = TARGET_Q_MAP[branch]
    selected["round24_utility_q_by_profile"] = UTILITY_Q_MAP[branch]
    selected["round24_stage_base_seeds"] = STAGE_SEEDS
    selected_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_common_worlds(branch_outs: list[Path]) -> None:
    """Fail if contemporaneous branches were not generated from identical worlds."""
    reference = None
    reference_path = None
    for branch_out in branch_outs:
        meta_path = branch_out / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        worlds = meta.get("world_seeds")
        if not isinstance(worlds, dict):
            raise ValueError(f"missing world_seeds in {meta_path}")
        if reference is None:
            reference, reference_path = worlds, meta_path
        elif worlds != reference:
            raise ValueError(f"branch worlds differ: {reference_path} vs {meta_path}")


def candidate_episode_rows(out: Path, stage: str) -> dict:
    with (out / f"{stage}_episode_metrics.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["scenario"], int(r["episode_id"])): r for r in rows
            if r["method"] == "page_predictive_cusum"}


def compare_pair(left_out: Path, right_out: Path, dest: Path,
                 left_name: str, right_name: str, stage: str, bootstrap: int) -> None:
    left = candidate_episode_rows(left_out, stage)
    right = candidate_episode_rows(right_out, stage)
    if left.keys() != right.keys():
        raise ValueError(f"episode keys differ for {left_name} vs {right_name}, stage={stage}")
    for key in left:
        left_seed = left[key].get("world_seed")
        right_seed = right[key].get("world_seed")
        if left_seed is not None and right_seed is not None and left_seed != right_seed:
            raise ValueError(f"world seed differs for {left_name} vs {right_name}: {key}")
    rows = []
    for mi, metric in enumerate(METRICS):
        by_scene = {}
        for sid in sorted({key[0] for key in left}):
            keys = sorted(key for key in left if key[0] == sid)
            diff = np.array([float(left[k][metric]) - float(right[k][metric]) for k in keys])
            if not np.isfinite(diff).all():
                raise ValueError(f"nonfinite comparison {stage}/{sid}/{metric}")
            by_scene[sid] = diff
            mean, lo, hi = r8.paired_ci(
                diff, STAGE_SEEDS[stage] + 1000 * mi + len(rows), bootstrap)
            rows.append({"stage": stage, "comparison": left_name + "_minus_" + right_name,
                         "scenario": sid, "metric": metric, "difference": mean,
                         "ci95_low": lo, "ci95_high": hi, "episodes": len(diff),
                         "independent_unit": "paired episode"})
        mean, lo, hi = r8.macro_ci(by_scene, STAGE_SEEDS[stage] + 500000 + 1000 * mi, bootstrap)
        rows.append({"stage": stage, "comparison": left_name + "_minus_" + right_name,
                     "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                     "difference": mean, "ci95_low": lo, "ci95_high": hi,
                     "episodes": min(len(v) for v in by_scene.values()),
                     "independent_unit": "paired episode within eight fixed scenarios"})
    write_csv(dest, rows)


def write_factorial_effects(root: Path, split_repeats: int, stage: str,
                            bootstrap: int) -> list[dict]:
    """Compute episode-paired L, U, and interaction contrasts per q split."""
    baseline_name = "Lfull_Ufull"
    if baseline_name not in BRANCH_METADATA:
        raise ValueError("factorial baseline is missing")
    baseline = candidate_episode_rows(root / baseline_name, stage)
    rows: list[dict] = []
    factor_names = ("likelihood_main", "utility_main", "LxU_interaction")
    for repetition in range(1, split_repeats + 1):
        names = {
            (1, 0): f"Lq32r{repetition:02d}_Ufull",
            (0, 1): f"Lfull_Uq32r{repetition:02d}",
            (1, 1): f"Lq32r{repetition:02d}_Uq32r{repetition:02d}",
        }
        candidates = {cell: candidate_episode_rows(root / name, stage)
                      for cell, name in names.items()}
        if any(candidate.keys() != baseline.keys() for candidate in candidates.values()):
            raise ValueError(f"factorial episode keys differ in {stage}, split {repetition}")
        for key in baseline:
            seeds = {baseline[key].get("world_seed")}
            seeds.update(candidate[key].get("world_seed") for candidate in candidates.values())
            if len(seeds) != 1:
                raise ValueError(f"factorial world seed mismatch for {key}, split {repetition}")

        for metric_index, metric in enumerate(METRICS):
            by_scenario = {}
            for scenario in sorted({key[0] for key in baseline}):
                keys = sorted(key for key in baseline if key[0] == scenario)
                y00 = np.array([float(baseline[k][metric]) for k in keys], dtype=np.float64)
                y10 = np.array([float(candidates[(1, 0)][k][metric]) for k in keys], dtype=np.float64)
                y01 = np.array([float(candidates[(0, 1)][k][metric]) for k in keys], dtype=np.float64)
                y11 = np.array([float(candidates[(1, 1)][k][metric]) for k in keys], dtype=np.float64)
                contrasts = {
                    "likelihood_main": 0.5 * ((y10 - y00) + (y11 - y01)),
                    "utility_main": 0.5 * ((y01 - y00) + (y11 - y10)),
                    "LxU_interaction": y11 - y10 - y01 + y00,
                }
                if not all(np.isfinite(values).all() for values in contrasts.values()):
                    raise ValueError(f"nonfinite factorial contrast {stage}/{scenario}/{metric}")
                by_scenario[scenario] = contrasts
                for factor_index, factor in enumerate(factor_names):
                    contrast = contrasts[factor]
                    _, lo, hi = r8.paired_ci(
                        contrast,
                        STAGE_SEEDS[stage] + 700000 + repetition * 10000
                        + metric_index * 100 + factor_index,
                        bootstrap,
                    )
                    rows.append({
                        "stage": stage, "split_repeat": repetition,
                        "scenario": scenario, "metric": metric, "factor": factor,
                        "difference": float(contrast.mean()), "ci95_low": lo,
                        "ci95_high": hi, "episodes": int(contrast.size),
                        "independent_unit": "paired episode within q split",
                    })

            macro_vectors = {
                factor: {scenario: values[factor] for scenario, values in by_scenario.items()}
                for factor in factor_names
            }
            for factor_index, factor in enumerate(factor_names):
                mean, lo, hi = r8.macro_ci(
                    macro_vectors[factor],
                    STAGE_SEEDS[stage] + 800000 + repetition * 10000
                    + metric_index * 100 + factor_index,
                    bootstrap,
                )
                rows.append({
                    "stage": stage, "split_repeat": repetition,
                    "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                    "factor": factor, "difference": mean, "ci95_low": lo,
                    "ci95_high": hi,
                    "episodes": min(len(x) for x in macro_vectors[factor].values()),
                    "independent_unit": "paired episode within eight fixed scenarios",
                })

    write_csv(root / f"factorial_effects_{stage}.csv", rows)
    summary = []
    frame = {}
    for row in rows:
        key = (row["scenario"], row["metric"], row["factor"])
        frame.setdefault(key, []).append(float(row["difference"]))
    for (scenario, metric, factor), values in sorted(frame.items()):
        arr = np.asarray(values, dtype=np.float64)
        summary.append({
            "stage": stage, "scenario": scenario, "metric": metric,
            "factor": factor, "q_splits": int(arr.size),
            "mean_split_effect": float(arr.mean()),
            "split_sd": float(arr.std(ddof=1)) if arr.size > 1 else "",
            "split_min": float(arr.min()), "split_max": float(arr.max()),
            "interpretation": "between-q-split sensitivity; not an episode bootstrap CI",
        })
    write_csv(root / f"factorial_effects_{stage}_split_summary.csv", summary)
    return rows


def load_round18_parameter_estimates() -> tuple[dict[str, dict], dict]:
    if not ROUND18_PARAMETER_FILE.is_file():
        raise FileNotFoundError(f"missing completed Round-18 parameter file: {ROUND18_PARAMETER_FILE}")
    status_path = ROUND18_PARAMETER_FILE.parents[1] / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("state") != "complete":
        raise ValueError("Round-18 run is not marked complete")
    source = json.loads(ROUND18_PARAMETER_FILE.read_text(encoding="utf-8"))
    if source.get("round") != 18:
        raise ValueError("parameter source is not a Round-18 MAP-EM artifact")
    raw_profiles = source.get("parameter_profiles", {})
    required = set(STABLE_SCENARIO_ORDER)
    if set(raw_profiles) != required:
        raise ValueError(f"profile mismatch: expected {sorted(required)}, got {sorted(raw_profiles)}")
    estimates = {}
    for profile, record in raw_profiles.items():
        rho, nu = float(record["rho"]), float(record["nu"])
        q = np.asarray(record["q"], dtype=np.float64)
        if (not 0.0 < rho < 1.0 or not 0.0 < nu < 1.0
                or q.shape != (4,) or not np.isfinite(q).all()
                or np.any(q <= 0.0) or np.any(q > 1.0)):
            raise ValueError(f"invalid frozen parameter estimate for {profile}")
        estimates[profile] = {"rho": rho, "nu": nu, "q": q.tolist(),
                              "source_round": 18, "profile_id": profile}
    return estimates, source


def load_round18_calibration_sequences() -> dict[str, dict[int, dict[str, np.ndarray]]]:
    if not ROUND18_SEQUENCE_FILE.is_file():
        raise FileNotFoundError(f"missing Round-18 calibration sequences: {ROUND18_SEQUENCE_FILE}")
    profile_data: dict[str, dict[int, dict[str, np.ndarray]]] = {
        profile: {} for profile in STABLE_SCENARIO_ORDER
    }
    horizon = 120
    with ROUND18_SEQUENCE_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected_columns = {"profile_id", "episode_id", "t", "cue", "action", "feedback"}
        if not expected_columns.issubset(set(reader.fieldnames or [])):
            raise ValueError("Round-18 calibration sequence file has an unexpected schema")
        for row in reader:
            profile = row["profile_id"]
            if profile not in profile_data:
                raise ValueError(f"unexpected profile in calibration sequence file: {profile}")
            episode = int(row["episode_id"])
            t = int(row["t"])
            if not 0 <= t < horizon:
                raise ValueError(f"sequence time index out of bounds: {t}")
            if episode not in profile_data[profile]:
                profile_data[profile][episode] = {
                    "cue": np.full(horizon, -1, dtype=np.int8),
                    "action": np.full(horizon, -1, dtype=np.int8),
                    "feedback": np.full(horizon, -1, dtype=np.int8),
                }
            current = profile_data[profile][episode]
            if current["cue"][t] != -1:
                raise ValueError(f"duplicate sequence position: profile={profile}, ep={episode}, t={t}")
            current["cue"][t] = int(row["cue"])
            current["action"][t] = int(row["action"])
            current["feedback"][t] = int(row["feedback"])

    for profile, episodes in profile_data.items():
        if len(episodes) != 512:
            raise ValueError(f"profile {profile} must have 512 calibration episodes; found {len(episodes)}")
        for episode, sequence in episodes.items():
            for field, values in sequence.items():
                if np.any(values < 0) or not np.isfinite(values).all():
                    raise ValueError(f"incomplete {field} sequence: profile={profile}, episode={episode}")
    return profile_data


def fit_q_only_map(cue: np.ndarray, action: np.ndarray, feedback: np.ndarray,
                   rho: float, nu: float, branch: str, profile: str,
                   max_iter: int = 200) -> tuple[np.ndarray, list[dict]]:
    """Fit q only by MAP-EM; rho and nu remain frozen at Round-18 estimates."""
    if cue.ndim != 2 or cue.shape[1] != 120 or action.shape != cue.shape or feedback.shape != cue.shape:
        raise ValueError("q calibration arrays must have matching [episodes,120] shapes")
    if not np.isfinite(rho) or not 0.0 < rho < 1.0 or not np.isfinite(nu) or not 0.0 < nu < 1.0:
        raise ValueError("frozen rho and nu must be finite probabilities in (0,1)")
    q = np.full(4, 0.75, dtype=np.float64)
    trace = []
    for iteration in range(1, max_iter + 1):
        stats = r19.hmm_sufficient_statistics(cue, action, feedback, rho, nu, q)
        trials = np.asarray(stats["q_trials"], dtype=np.float64)
        successes = np.asarray(stats["q_successes"], dtype=np.float64)
        if (trials.shape != (4,) or successes.shape != (4,)
                or not np.isfinite(trials).all() or not np.isfinite(successes).all()
                or np.any(trials < 0.0) or np.any(successes < -1e-10)
                or np.any(successes - trials > 1e-8)):
            raise FloatingPointError(f"invalid expected q sufficient statistics: {profile}/{branch}")
        q_new = np.clip((successes + 1.0) / (trials + 2.0), 1e-5, 1.0 - 1e-5)
        step = float(np.max(np.abs(q_new - q)))
        trace.append({
            "branch": branch, "profile_id": profile, "iteration": iteration,
            "q0": float(q_new[0]), "q1": float(q_new[1]),
            "q2": float(q_new[2]), "q3": float(q_new[3]),
            "trials0": float(trials[0]), "trials1": float(trials[1]),
            "trials2": float(trials[2]), "trials3": float(trials[3]),
            "successes0": float(successes[0]), "successes1": float(successes[1]),
            "successes2": float(successes[2]), "successes3": float(successes[3]),
            "max_abs_q_step": step,
        })
        q = q_new
        if step < 1e-6:
            return q, trace
    raise RuntimeError(f"q-only MAP-EM did not converge in {max_iter} iterations: {profile}/{branch}")


def build_target_q_maps(parameter_source: dict) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict], list[dict], list[dict]]:
    sequences = load_round18_calibration_sequences()
    estimates = ESTIMATED_PARAMETER_MAP
    truth_profiles = parameter_source.get("parameter_profiles", {})
    maps: dict[str, dict[str, list[float]]] = {}
    branch_meta: dict[str, dict] = {}
    trace_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    full_branch = "q_n512_full"
    maps[full_branch] = {}
    branch_meta[full_branch] = {"sample_episodes_per_profile": 512,
                                "subset_repeat": "all_data", "subset_seed": None}
    for profile in STABLE_SCENARIO_ORDER:
        selected = [sequences[profile][episode_id] for episode_id in sorted(sequences[profile])]
        cue = np.stack([x["cue"] for x in selected]).astype(np.int64)
        action = np.stack([x["action"] for x in selected]).astype(np.int64)
        feedback = np.stack([x["feedback"] for x in selected]).astype(np.int64)
        params = estimates[profile]
        q_hat, trace = fit_q_only_map(cue, action, feedback,
                                     float(params["rho"]), float(params["nu"]),
                                     full_branch, profile)
        maps[full_branch][profile] = q_hat.tolist()
        trace_rows.extend(trace)
        truth = truth_profiles.get(profile, {}).get("validation_only_truth", {}).get("q")
        if truth is not None:
            for a in range(4):
                diagnostic_rows.append({
                    "branch": full_branch, "sample_episodes_per_profile": 512,
                    "subset_repeat": "all_data", "subset_seed": "",
                    "profile_id": profile, "action": a,
                    "q_estimate": float(q_hat[a]), "validation_only_q": float(truth[a]),
                    "absolute_error": abs(float(q_hat[a]) - float(truth[a])),
                    "truth_use": "post-fit diagnostic only; excluded from the q estimator and controller",
                })

    for repetition, subset_seed in enumerate(Q_RESAMPLE_SEEDS, start=1):
        branch = f"q_noisy32_r{repetition:02d}"
        maps[branch] = {profile: list(values) for profile, values in maps[full_branch].items()}
        branch_meta[branch] = {
            "sample_episodes_per_profile": 32,
            "resampled_profile": NOISY_PROXY_PROFILE,
            "other_profiles": "fixed to full Round-22 512-episode q-only MAP-EM estimates",
            "subset_repeat": repetition,
            "subset_seed": subset_seed,
        }
        episode_ids = sorted(
            sequences[NOISY_PROXY_PROFILE],
            key=lambda episode_id: hashlib.sha256(
                f"{subset_seed}|{NOISY_PROXY_PROFILE}|{episode_id}".encode("utf-8")).hexdigest(),
        )
        selected = [sequences[NOISY_PROXY_PROFILE][episode_id] for episode_id in episode_ids[:32]]
        cue = np.stack([x["cue"] for x in selected]).astype(np.int64)
        action = np.stack([x["action"] for x in selected]).astype(np.int64)
        feedback = np.stack([x["feedback"] for x in selected]).astype(np.int64)
        params = estimates[NOISY_PROXY_PROFILE]
        q_hat, trace = fit_q_only_map(cue, action, feedback,
                                     float(params["rho"]), float(params["nu"]),
                                     branch, NOISY_PROXY_PROFILE)
        maps[branch][NOISY_PROXY_PROFILE] = q_hat.tolist()
        trace_rows.extend(trace)
        truth = truth_profiles.get(NOISY_PROXY_PROFILE, {}).get("validation_only_truth", {}).get("q")
        if truth is not None:
            for a in range(4):
                diagnostic_rows.append({
                    "branch": branch, "sample_episodes_per_profile": 32,
                    "subset_repeat": repetition, "subset_seed": subset_seed,
                    "profile_id": NOISY_PROXY_PROFILE, "action": a,
                    "q_estimate": float(q_hat[a]), "validation_only_q": float(truth[a]),
                    "absolute_error": abs(float(q_hat[a]) - float(truth[a])),
                    "truth_use": "post-fit diagnostic only; excluded from the q estimator and controller",
                })
    return maps, branch_meta, trace_rows, diagnostic_rows


def build_factorial_q_maps(split_repeats: int) -> tuple[dict, dict, dict, dict]:
    """Load frozen Round-23 estimates and assign q independently to L and U."""
    if not 1 <= split_repeats <= 10:
        raise ValueError("split_repeats must be between 1 and 10")
    if not ROUND23_Q_FILE.is_file():
        raise FileNotFoundError(ROUND23_Q_FILE)
    source = json.loads(ROUND23_Q_FILE.read_text(encoding="utf-8"))
    source_maps = source.get("target_q_maps")
    source_specs = source.get("branch_sample_specs", {})
    if not isinstance(source_maps, dict) or "q_n512_full" not in source_maps:
        raise ValueError("Round-23 q file lacks q_n512_full target map")
    full = source_maps["q_n512_full"]
    likelihood_maps: dict[str, dict[str, list[float]]] = {"Lfull_Ufull": full}
    utility_maps: dict[str, dict[str, list[float]]] = {"Lfull_Ufull": full}
    specs: dict[str, dict] = {
        "Lfull_Ufull": {
            "likelihood_level": "full_n512", "utility_level": "full_n512",
            "factor_l": 0, "factor_u": 0,
            "split_repeat": None, "split_seed": None,
        }
    }
    for repetition in range(1, split_repeats + 1):
        source_branch = f"q_noisy32_r{repetition:02d}"
        if source_branch not in source_maps:
            raise ValueError(f"missing frozen q32 map {source_branch}")
        q32 = source_maps[source_branch]
        split_seed = source_specs.get(source_branch, {}).get("subset_seed")
        factor_arms = (
            (f"Lq32r{repetition:02d}_Ufull", q32, full, "q32", "full_n512"),
            (f"Lfull_Uq32r{repetition:02d}", full, q32, "full_n512", "q32"),
            (f"Lq32r{repetition:02d}_Uq32r{repetition:02d}", q32, q32, "q32", "q32"),
        )
        for branch, q_likelihood, q_utility, l_level, u_level in factor_arms:
            likelihood_maps[branch] = q_likelihood
            utility_maps[branch] = q_utility
            specs[branch] = {
                "likelihood_level": l_level,
                "utility_level": u_level,
                "factor_l": int(l_level == "q32"),
                "factor_u": int(u_level == "q32"),
                "split_repeat": repetition,
                "split_seed": split_seed,
                "source_round23_branch": source_branch,
                "changed_profile": NOISY_PROXY_PROFILE,
            }
    return likelihood_maps, utility_maps, specs, source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--forecast-calibration-episodes", type=int, default=512)
    ap.add_argument("--threshold-calibration-episodes", type=int, default=512)
    ap.add_argument("--rate-calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--split-repeats", type=int, default=10,
                    help="use the first N frozen Round-23 q32 splits; set 1 for smoke runs")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="add a fixed offset to every stage seed (use a disjoint offset for smoke runs)")
    args = ap.parse_args()
    if min(args.forecast_calibration_episodes, args.threshold_calibration_episodes,
           args.rate_calibration_episodes, args.dev_episodes, args.evaluation_episodes) < 2:
        raise ValueError("each stage requires at least two episodes")
    if args.bootstrap < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    if not 1 <= args.split_repeats <= 10:
        raise ValueError("split-repeats must be between 1 and 10")
    if args.seed_offset:
        global STAGE_SEEDS, STAGE_BY_SEED
        STAGE_SEEDS = {k: int(v + args.seed_offset) for k, v in STAGE_SEEDS.items()}
        STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    global ESTIMATED_PARAMETER_MAP, TARGET_Q_MAP, UTILITY_Q_MAP, BRANCH_METADATA
    round18_estimates, _parameter_source = load_round18_parameter_estimates()
    ESTIMATED_PARAMETER_MAP = {
        profile: {"rho": item["rho"], "nu": item["nu"],
                  "source_round": 18, "profile_id": profile}
        for profile, item in round18_estimates.items()
    }
    TARGET_Q_MAP, UTILITY_Q_MAP, BRANCH_METADATA, q_source = build_factorial_q_maps(args.split_repeats)
    args.out.mkdir(parents=True, exist_ok=False)
    design = ROOT / "ROUND24_Q_PATHWAY_FACTORIAL_DESIGN.md"
    (args.out / "round24_design_snapshot.md").write_text(design.read_text(encoding="utf-8"),
                                                         encoding="utf-8")
    r14.r1.write_json(args.out / "frozen_parameter_snapshot.json", {
        "source_file": str(ROUND18_PARAMETER_FILE.relative_to(ROOT)),
        "source_sha256": sha256_file(ROUND18_PARAMETER_FILE),
        "source_round": 18,
        "estimates_only": ESTIMATED_PARAMETER_MAP,
        "q_estimates_frozen_from_round23": str(ROUND23_Q_FILE.relative_to(ROOT)),
        "round23_q_file_sha256": sha256_file(ROUND23_Q_FILE),
        "validation_only_truth_fields_removed": True,
    })
    r14.r1.write_json(args.out / "q_factorial_maps.json", {
        "source_file": str(ROUND23_Q_FILE.relative_to(ROOT)),
        "source_sha256": sha256_file(ROUND23_Q_FILE),
        "likelihood_q_maps": TARGET_Q_MAP,
        "utility_q_maps": UTILITY_Q_MAP,
        "branch_specs": BRANCH_METADATA,
        "q_fits_recomputed": False,
    })

    branches = tuple(TARGET_Q_MAP)
    for branch in branches:
        out = args.out / branch
        r14.r1.write_json(args.out / "status.json",
                          {"state": "running", "branch": branch})
        print(f"ROUND24 START {branch}", flush=True)
        run_branch(out, args, branch)
        annotate_branch(out, branch)
        print(f"ROUND24 COMPLETE {branch}", flush=True)

    branch_outs = [args.out / branch for branch in branches]
    validate_common_worlds(branch_outs)
    comparison_files = []
    for stage in ("dev", "evaluation"):
        for candidate in branches:
            if candidate == "Lfull_Ufull":
                continue
            baseline = "Lfull_Ufull"
            filename = f"{candidate}_minus_{baseline}_{stage}.csv"
            compare_pair(args.out / candidate, args.out / baseline,
                         args.out / filename,
                         candidate, baseline, stage, args.bootstrap)
            comparison_files.append(filename)
        write_factorial_effects(args.out, args.split_repeats, stage, args.bootstrap)

    r14.r1.write_json(args.out / "metadata.json", {
        "round": 24,
        "title": "Factorial separation of q in HMM feedback likelihood and expected-pass utility",
        "one_changed_submodule": "A 2x2 q-channel intervention independently changes the noisy historical-proxy q used by the HMM likelihood and the q multiplier used by the expected-pass target; per-arm calibration is rerun identically.",
        "parameter_access": "q vectors are frozen from Round 23; rho and nu from Round 18. Validation-only q truth is not passed to the filter, utility target, policy, or calibration.",
        "branches": list(branches),
        "branch_sample_specs": BRANCH_METADATA,
        "q_source_file": str(ROUND23_Q_FILE.relative_to(ROOT)),
        "q_source_sha256": sha256_file(ROUND23_Q_FILE),
        "q_split_seeds": [BRANCH_METADATA[f"Lq32r{r:02d}_Ufull"]["split_seed"]
                          for r in range(1, args.split_repeats + 1)],
        "q_sample_sizes": {"changed_profile": NOISY_PROXY_PROFILE, "q32_episodes": 32,
                            "q_splits": args.split_repeats, "full_q_episodes": 512},
        "counts_per_condition": {
            "forecast_calibration": args.forecast_calibration_episodes,
            "threshold_calibration": args.threshold_calibration_episodes,
            "rate_calibration": args.rate_calibration_episodes,
            "dev": args.dev_episodes, "evaluation": args.evaluation_episodes},
        "bootstrap_reps": args.bootstrap, "stage_base_seeds": STAGE_SEEDS,
        "round18_parameter_file": str(ROUND18_PARAMETER_FILE.relative_to(ROOT)),
        "round18_parameter_sha256": sha256_file(ROUND18_PARAMETER_FILE),
        "round18_sequence_file": str(ROUND18_SEQUENCE_FILE.relative_to(ROOT)),
        "round18_sequence_sha256": sha256_file(ROUND18_SEQUENCE_FILE),
        "round18_full_source_sha256": sha256_file(Path(__file__).with_name("round18_estimated_parameter_hmm.py")),
        "round23_q_source_sha256": sha256_file(ROUND23_Q_FILE),
        "runner_sha256": sha256_file(Path(__file__)),
        "design_sha256": sha256_file(design),
        "round14_sha256": sha256_file(Path(r14.__file__)),
        "comparison_files": comparison_files,
        "factorial_effect_files": [f"factorial_effects_{stage}.csv" for stage in ("dev", "evaluation")],
        "statistics": "Episode-paired bootstrap is conditional on a frozen q split; across-split mean, sample SD, and range are reported separately. q splits are distinct subsets from one finite calibration pool.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    r14.r1.write_json(args.out / "status.json",
                      {"state": "complete", "branches": list(branches),
                       "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out),
                      "branches": list(branches)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

