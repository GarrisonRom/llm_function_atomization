#!/usr/bin/env python3
"""Round 16: finite-grid generalized Page-CUSUM for unknown decline size."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import round14_calibrated_predictive_cusum as r14
import round8_gated_memory as r8

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "run_20261129_round16_generalized_cusum"
DECLINES = np.array([0.05, 0.10, 0.20, 0.40], dtype=np.float64)
STAGE_SEEDS = {
    "forecast_calibration": 2026112971,
    "threshold_calibration": 2026112972,
    "rate_calibration": 2026112973,
    "dev": 2026112974,
    "evaluation": 2026112975,
}
STAGE_BY_SEED = {v: k for k, v in STAGE_SEEDS.items()}
CAPTURE_CALLS = {k: 0 for k in ("rate_calibration", "dev", "evaluation")}
STEP_DIAGNOSTICS: list[dict] = []
EPISODE_DIAGNOSTICS: list[dict] = []
DETECTOR_METRICS = ("all_pass", "all_accuracy", "immediate_pass",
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
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def capture_diagnostics(stage: str, scenario: str, episodes: int, horizon: int,
                        declines: np.ndarray, ell_trace: np.ndarray,
                        cusum_trace: np.ndarray, signal_trace: np.ndarray,
                        active_trace: np.ndarray, p0_trace: np.ndarray,
                        p1_trace: np.ndarray, passed_trace: np.ndarray,
                        threshold: float, world_seed: int) -> None:
    # ell/C shapes [E,T,D]; signal/active/p0/pass shapes [E,T];
    # p1 shape [E,T,D].
    E, T, D = ell_trace.shape
    if (E, T, D) != (episodes, horizon, len(declines)):
        raise ValueError("invalid generalized-CUSUM diagnostic tensor shape")
    first_cross = np.full((E, D), -1, dtype=np.int16)
    for j in range(D):
        mask = cusum_trace[:, :, j] > threshold
        has = mask.any(axis=1)
        first = np.argmax(mask, axis=1)
        first_cross[has, j] = first[has].astype(np.int16)
    maxima = cusum_trace.max(axis=1)
    for t in range(T):
        active_fraction = np.array([
            np.mean((signal_trace[:, t] > 0.0) & (active_trace[:, t] == j))
            for j in range(D)
        ])
        for j, decline in enumerate(declines):
            STEP_DIAGNOSTICS.append({
                "stage": stage, "scenario": scenario, "t": t, "decline": float(decline),
                "mean_pass": float(passed_trace[:, t].mean()),
                "mean_p0": float(p0_trace[:, t].mean()),
                "mean_p1": float(p1_trace[:, t, j].mean()),
                "mean_llr": float(ell_trace[:, t, j].mean()),
                "mean_cusum": float(cusum_trace[:, t, j].mean()),
                "active_argmax_fraction": float(active_fraction[j]),
                "per_alternative_step_crossing_rate": float((cusum_trace[:, t, j] > threshold).mean()),
                "max_family_signal_mean": float(signal_trace[:, t].mean()),
                "threshold": float(threshold), "episodes": E, "world_seed": int(world_seed),
            })
    for ep in range(E):
        for j, decline in enumerate(declines):
            EPISODE_DIAGNOSTICS.append({
                "stage": stage, "scenario": scenario, "episode_id": ep,
                "world_seed": int(world_seed), "decline": float(decline),
                "max_cusum_for_decline": float(maxima[ep, j]),
                "crossed_family_threshold": bool(first_cross[ep, j] >= 0),
                "first_cross_t": int(first_cross[ep, j]) if first_cross[ep, j] >= 0 else "",
                "family_crossed_any_alternative": bool(signal_trace[ep].max() > threshold),
                "family_max_signal": float(signal_trace[ep].max()),
                "episode_active_decline": float(declines[int(np.argmax(maxima[ep]))]),
            })


def run_generalized_cusum(cfg, world, rates: np.ndarray, alarm_threshold: float,
                          gate_gain: float = r14.GATE_GAIN,
                          calibrator: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """Run four parallel Page statistics; gate from their max."""
    if not np.isfinite(alarm_threshold) or alarm_threshold < 0:
        raise ValueError("CUSUM threshold must be finite and nonnegative")
    if not np.isfinite(gate_gain) or gate_gain < 0:
        raise ValueError("gate gain must be finite and nonnegative")
    goals, obs, _, ua, uo = world
    E, T = cfg.episodes, cfg.horizon
    if goals.shape != (E, T + 1) or obs.shape != (E, T + 1):
        raise ValueError("invalid world tensor shape")
    if ua.shape != (E, T) or uo.shape != (E, T):
        raise ValueError("invalid random-number tensor shape")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must be four finite probabilities")
    rows = np.arange(E)
    D = DECLINES.size
    memory = np.zeros((E, 4, 4), dtype=np.float64)
    run_prob = np.zeros((E, T + 1), dtype=np.float64)
    run_prob[:, 0] = 1.0
    alpha = np.ones((E, T + 1, 4, 4), dtype=np.float32)
    beta = np.ones_like(alpha)
    cusum = np.zeros((E, D), dtype=np.float64)

    actions = np.empty((E, T), dtype=np.int8)
    passed_trace = np.empty((E, T), dtype=np.float32)
    correct_trace = np.empty((E, T), dtype=np.float32)
    eta_trace = np.empty((E, T), dtype=np.float32)
    signal_trace = np.empty((E, T), dtype=np.float32)
    selected_increment_trace = np.empty((E, T), dtype=np.float32)
    p0_trace = np.empty((E, T), dtype=np.float32)
    raw_p0_trace = np.empty((E, T), dtype=np.float32)
    selected_p1_trace = np.empty((E, T), dtype=np.float32)
    trigger_trace = np.empty((E, T), dtype=bool)

    capture_stage = STAGE_BY_SEED.get(int(cfg.seed))
    capture_scenario = None
    capture_seed = None
    if gate_gain > 0.0 and capture_stage in CAPTURE_CALLS:
        scenario_ids = list(r14.r12.scenario_map())
        call_i = CAPTURE_CALLS[capture_stage]
        if call_i >= len(scenario_ids):
            raise RuntimeError(f"too many diagnostic calls for {capture_stage}")
        capture_scenario = scenario_ids[call_i]
        capture_seed = r14.r1.world_seed(STAGE_SEEDS[capture_stage],
                                         capture_scenario.split("__", 1)[0])
        CAPTURE_CALLS[capture_stage] += 1

    eps = 1e-6
    llr_trace = np.empty((E, T, D), dtype=np.float32) if capture_scenario else None
    path_trace = np.empty((E, T, D), dtype=np.float32) if capture_scenario else None
    alt_trace = np.empty((E, T, D), dtype=np.float32) if capture_scenario else None
    active_trace = np.empty((E, T), dtype=np.int8) if capture_scenario else None

    for t in range(T):
        cue = obs[:, t]
        target = goals[:, t]
        action = r14.r8.comp.categorical_softmax(
            memory[rows, cue] / r14.TEMPERATURE, ua[:, t], 1.0)
        mem0 = memory[rows, cue, action].copy()
        passed = (action == target) & (uo[:, t] < rates[target])
        b = passed.astype(np.float64)

        old_prob = run_prob
        old_alpha = alpha[rows, :, cue, action].astype(np.float64)
        old_beta = beta[rows, :, cue, action].astype(np.float64)
        q_run = old_alpha / (old_alpha + old_beta)
        raw_p0 = np.sum(old_prob * q_run, axis=1)
        raw_p0 = np.clip(raw_p0, eps, 1.0 - eps)
        p0 = raw_p0 if calibrator is None else r14.apply_calibrator(raw_p0, calibrator)
        p0 = np.clip(p0, eps, 1.0 - eps)

        p1 = np.clip(p0[:, None] - DECLINES[None, :], 0.05, 0.95)
        ell = np.where(
            b[:, None] > 0.5,
            np.log(p1 / p0[:, None]),
            np.log((1.0 - p1) / (1.0 - p0[:, None])),
        )
        cusum = np.maximum(0.0, cusum + ell)
        active = np.argmax(cusum, axis=1)
        signal = np.max(cusum, axis=1)
        selected_p1 = p1[rows, active]
        selected_ell = ell[rows, active]
        trigger = signal > alarm_threshold

        likelihood = np.where(b[:, None] > 0.5, q_run, 1.0 - q_run)
        cp_unnorm = r14.HAZARD * 0.5 * old_prob.sum(axis=1)
        growth = (1.0 - r14.HAZARD) * old_prob[:, :-1] * likelihood[:, :-1]
        normalizer = cp_unnorm + growth.sum(axis=1)
        if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0.0):
            raise FloatingPointError(f"invalid BOCPD normalization at global t={t}")
        cp_prob = cp_unnorm / normalizer
        new_prob = np.zeros_like(old_prob)
        new_prob[:, 0] = cp_prob
        new_prob[:, 1:] = growth / normalizer[:, None]

        new_alpha = np.ones_like(alpha)
        new_beta = np.ones_like(beta)
        new_alpha[:, 0, cue, action] = 1.0 + b.astype(np.float32)
        new_beta[:, 0, cue, action] = 1.0 + (1.0 - b).astype(np.float32)
        ep_idx = rows[:, None]
        run_idx = np.arange(1, T + 1, dtype=np.int64)[None, :]
        new_alpha[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            alpha[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + b[:, None])
        new_beta[ep_idx, run_idx, cue[:, None], action[:, None]] = (
            beta[ep_idx, run_idx - 1, cue[:, None], action[:, None]] + (1.0 - b[:, None]))

        eta = np.clip(r14.ETA0 + gate_gain * np.maximum(signal - alarm_threshold, 0.0),
                      0.02, 0.95)
        memory[rows, cue, action] = (1.0 - eta) * mem0 + eta * (2.0 * b - 1.0)
        run_prob, alpha, beta = new_prob, new_alpha, new_beta

        actions[:, t] = action
        passed_trace[:, t] = b
        correct_trace[:, t] = (action == target).astype(np.float32)
        eta_trace[:, t] = eta
        signal_trace[:, t] = signal
        selected_increment_trace[:, t] = selected_ell
        p0_trace[:, t] = p0
        raw_p0_trace[:, t] = raw_p0
        selected_p1_trace[:, t] = selected_p1
        trigger_trace[:, t] = trigger
        if capture_scenario:
            llr_trace[:, t, :] = ell
            path_trace[:, t, :] = cusum
            alt_trace[:, t, :] = p1
            active_trace[:, t] = active

    result = r14.summarize_cusum(
        actions, passed_trace, correct_trace, eta_trace, signal_trace,
        selected_increment_trace, p0_trace, selected_p1_trace, trigger_trace, raw_p0_trace)
    if capture_scenario:
        capture_diagnostics(capture_stage, capture_scenario, E, T, DECLINES,
                            llr_trace, path_trace, signal_trace, active_trace,
                            p0_trace, alt_trace, passed_trace, alarm_threshold, capture_seed)
    return result


def run_r14(out: Path, args, generalized: bool) -> None:
    old_argv, old_seeds = sys.argv, r14.STAGE_SEEDS
    old_runner = r14.run_page_bf_cusum
    r14.STAGE_SEEDS = STAGE_SEEDS.copy()
    if generalized:
        r14.run_page_bf_cusum = run_generalized_cusum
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
    finally:
        sys.argv = old_argv
        r14.STAGE_SEEDS = old_seeds
        r14.run_page_bf_cusum = old_runner


def add_branch_metadata(out: Path, generalized: bool) -> None:
    p = out / "metadata.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["round"] = 16
    meta["title"] = ("Finite-grid generalized likelihood Page CUSUM" if generalized
                     else "Fixed decline 0.40 Page-CUSUM ablation")
    meta["one_changed_submodule"] = (
        "Finite alternative family D=[0.05,0.10,0.20,0.40], parallel Page recursions and max signal"
        if generalized else "Fixed single decline d=0.40, used as the Round-16 detector ablation")
    meta["round16_detection_family"] = {
        "generalized": bool(generalized),
        "declines": DECLINES.tolist() if generalized else [0.40],
        "signal": "max over independent Page-CUSUM tracks; not a mixture likelihood" if generalized
                  else "single Page-CUSUM track",
        "round16_stage_seeds": STAGE_SEEDS,
    }
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    selected_path = out / "selected_parameters.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    selected["round16_detection_family"] = meta["round16_detection_family"]
    selected_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")


def read_episode_candidate(out: Path, stage: str) -> dict:
    path = out / f"{stage}_episode_metrics.csv"
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["scenario"], int(r["episode_id"])): r for r in rows
            if r["method"] == "page_predictive_cusum"}


def detector_comparison(candidate_out: Path, fixed_out: Path, out: Path,
                        stage: str, bootstrap: int) -> list[dict]:
    cand, fixed = read_episode_candidate(candidate_out, stage), read_episode_candidate(fixed_out, stage)
    if cand.keys() != fixed.keys():
        raise ValueError(f"candidate/fixed-delta episode keys differ at {stage}")
    by_metric = {}
    rows = []
    for mi, metric in enumerate(DETECTOR_METRICS):
        by_scene = {}
        scenarios = sorted({key[0] for key in cand})
        for sid in scenarios:
            keys = sorted(key for key in cand if key[0] == sid)
            diffs = np.array([float(cand[k][metric]) - float(fixed[k][metric]) for k in keys])
            if not np.isfinite(diffs).all():
                raise ValueError(f"nonfinite comparison value {stage}/{sid}/{metric}")
            by_scene[sid] = diffs
            mean, lo, hi = r8.paired_ci(diffs, STAGE_SEEDS[stage] + mi * 1000 + len(rows), bootstrap)
            rows.append({"stage": stage, "comparison": "multi_delta_minus_fixed_delta_0_40",
                         "scenario": sid, "metric": metric, "difference": mean,
                         "ci95_low": lo, "ci95_high": hi, "episodes": len(diffs),
                         "independent_unit": "paired episode"})
        mean, lo, hi = r8.macro_ci(by_scene, STAGE_SEEDS[stage] + 500000 + mi * 1000, bootstrap)
        rows.append({"stage": stage, "comparison": "multi_delta_minus_fixed_delta_0_40",
                     "scenario": "EQUAL_WEIGHT_MACRO", "metric": metric,
                     "difference": mean, "ci95_low": lo, "ci95_high": hi,
                     "episodes": min(map(len, by_scene.values())),
                     "independent_unit": "paired episode within four fixed base worlds"})
        by_metric[metric] = by_scene
    write_csv(out, rows)
    return rows


def add_task_outcomes_to_diagnostics(root: Path) -> None:
    ep_path = root / "round16_alternative_episode_diagnostics.csv"
    if not EPISODE_DIAGNOSTICS:
        return
    eval_candidate = read_episode_candidate(root / "multi_delta", "evaluation")
    rows = []
    for row in EPISODE_DIAGNOSTICS:
        if row["stage"] == "evaluation":
            key = (row["scenario"], int(row["episode_id"]))
            task = eval_candidate[key]
            row = {**row, "all_pass": float(task["all_pass"]),
                   "all_accuracy": float(task["all_accuracy"]),
                   "mean_eta": float(task["mean_eta"]),
                   "brier": float(task["brier"]),
                   "episode_any_trigger": task["episode_any_trigger"]}
        rows.append(row)
    write_csv(ep_path, rows)
    write_csv(root / "round16_alternative_step_diagnostics.csv", STEP_DIAGNOSTICS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--forecast-calibration-episodes", type=int, default=512)
    ap.add_argument("--threshold-calibration-episodes", type=int, default=512)
    ap.add_argument("--rate-calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    if min(args.forecast_calibration_episodes, args.threshold_calibration_episodes,
           args.rate_calibration_episodes, args.dev_episodes, args.evaluation_episodes) < 2:
        raise ValueError("each stage requires at least two episodes")
    if args.bootstrap < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=False)
    design = ROOT / "ROUND16_GENERALIZED_CUSUM_DESIGN.md"
    (args.out / "round16_design_snapshot.md").write_text(design.read_text(encoding="utf-8"),
                                                         encoding="utf-8")
    r14.r1.write_json(args.out / "status.json", {"state": "running", "stage": "generalized"})
    generalized_out = args.out / "multi_delta"
    print("ROUND16 START multi_delta", flush=True)
    run_r14(generalized_out, args, generalized=True)
    add_branch_metadata(generalized_out, generalized=True)
    print("ROUND16 COMPLETE multi_delta", flush=True)

    r14.r1.write_json(args.out / "status.json", {"state": "running", "stage": "fixed_delta_ablation"})
    fixed_out = args.out / "fixed_delta_0_40"
    print("ROUND16 START fixed_delta_0_40 ablation", flush=True)
    run_r14(fixed_out, args, generalized=False)
    add_branch_metadata(fixed_out, generalized=False)
    print("ROUND16 COMPLETE fixed_delta_0_40", flush=True)

    detector_comparison(generalized_out, fixed_out,
                        args.out / "detector_paired_comparison_dev.csv",
                        "dev", args.bootstrap)
    detector_comparison(generalized_out, fixed_out,
                        args.out / "detector_paired_comparison_evaluation.csv",
                        "evaluation", args.bootstrap)
    add_task_outcomes_to_diagnostics(args.out)
    r14.r1.write_json(args.out / "metadata.json", {
        "round": 16,
        "title": "Finite-grid generalized likelihood Page-CUSUM versus fixed decline alternative",
        "one_changed_submodule": "Alternative decline magnitude family in the Page-CUSUM evidence module; the fixed d=0.40 branch is a controlled ablation.",
        "decline_grid": DECLINES.tolist(),
        "counts_per_condition": {
            "forecast_calibration": args.forecast_calibration_episodes,
            "threshold_calibration": args.threshold_calibration_episodes,
            "rate_calibration": args.rate_calibration_episodes,
            "dev": args.dev_episodes, "evaluation": args.evaluation_episodes},
        "bootstrap_reps": args.bootstrap, "stage_base_seeds": STAGE_SEEDS,
        "runner_sha256": sha256_file(Path(__file__)),
        "design_sha256": sha256_file(design),
        "round14_sha256": sha256_file(Path(r14.__file__)),
        "diagnostics": ["round16_alternative_step_diagnostics.csv",
                        "round16_alternative_episode_diagnostics.csv"],
        "comparison_files": ["detector_paired_comparison_dev.csv",
                             "detector_paired_comparison_evaluation.csv"],
        "statistics": "Episode-level paired bootstrap; macro across eight fixed conditions with joint resampling of two feedback modes inside each of four fixed base worlds.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    r14.r1.write_json(args.out / "status.json", {
        "state": "complete", "methods": ["multi_delta", "fixed_delta_0_40"],
        "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

