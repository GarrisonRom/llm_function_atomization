#!/usr/bin/env python3
"""Replay frozen round-7 policies on exactly the recorded worlds for diagnostics.

Read-only with respect to older runs. All output is written into a new directory.
The candidate and control are both sequential policies; conditional state summaries
are descriptive, because their histories differ after their first different action.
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

import compare_literature as comp
import iterative_tune_round1 as r1
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "run_20261127_round7"
METHODS = ("signed_rate", "matched_signed")
WINDOWS = (("all", 0, 120), ("early", 0, 30), ("pre_shift", 30, 60),
           ("immediate_post", 60, 70), ("post_early", 70, 90), ("post_late", 90, 120),
           ("second_half", 60, 120))


def replay(cfg, world, rates, method, params):
    goals, obs, _, action_uniform, outcome_uniform = world
    e, h = cfg.episodes, cfg.horizon
    if h != 120 or len(rates) != 4 or method not in METHODS:
        raise ValueError("unexpected horizon, rates, or method")
    p = np.zeros((e, 4, 4), dtype=np.float64)
    z = np.zeros((e, 4, 4), dtype=np.float64)
    ridx = np.arange(e)
    out = {k: np.empty((e, h), dtype=np.float32) for k in (
        "prior_p", "prior_z", "eta", "prediction", "abs_error", "brier", "memory_delta")}
    out.update({k: np.empty((e, h), dtype=np.int8) for k in (
        "action", "correct", "passed", "target", "observation")})
    for t in range(h):
        s, target = obs[:, t], goals[:, t]
        action = comp.categorical_softmax(p[ridx, s] / params["temperature"], action_uniform[:, t], 1.)
        old_p, old_z = p[ridx, s, action].copy(), z[ridx, s, action].copy()
        eta = (np.clip(params["eta0"] + params["kappa"] * np.abs(old_z), .02, .95)
               if method == "signed_rate" else np.full(e, params["eta"]))
        correct = action == target
        passed = correct & (outcome_uniform[:, t] < rates[target])
        prediction = (old_p + 1.) / 2.
        error = passed - prediction
        updated_p = (1. - eta) * old_p + eta * (2. * passed - 1.)
        p[ridx, s, action] = updated_p
        z[ridx, s, action] = .8 * old_z + .2 * error
        for key, value in (("prior_p", old_p), ("prior_z", old_z), ("eta", eta),
                           ("prediction", prediction), ("abs_error", np.abs(error)),
                           ("brier", error**2), ("memory_delta", np.abs(updated_p - old_p)),
                           ("action", action), ("correct", correct), ("passed", passed),
                           ("target", target), ("observation", s)):
            out[key][:, t] = value
    return out


def mean_ci(difference, seed, reps):
    rng = np.random.default_rng(seed)
    n = len(difference)
    out = np.empty(reps)
    for start in range(0, reps, 64):
        end = min(start + 64, reps)
        out[start:end] = difference[rng.integers(0, n, size=(end-start, n))].mean(axis=1)
    return float(difference.mean()), *map(float, np.quantile(out, [.025, .975]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "run_20261127_round7_mechanism")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    if args.bootstrap < 100 or (args.out.exists() and any(args.out.iterdir())):
        raise ValueError("invalid bootstrap count or output exists")
    status = json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("round 7 incomplete")
    metadata = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    chosen = json.loads((SOURCE / "selected_parameters.json").read_text(encoding="utf-8"))
    historical = sim.load_historical_proxy()
    if historical["sha256"] != metadata["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy file changed")
    for path in (Path(r1.__file__), Path(sim.__file__), Path(comp.__file__)):
        if r1.file_hash(path) != metadata["code_sha256"][path.name]:
            raise ValueError(f"recorded source changed: {path.name}")
    cfg = sim.Config(**metadata["stage_configs"]["evaluation"])
    if cfg.horizon != 120:
        raise ValueError("diagnostic windows require horizon 120")
    proxy = np.array([historical["counts"][x]["rate"] for x in sim.OPERATIONS])
    prior = {}
    with (SOURCE / "evaluation_episode_metrics.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in METHODS:
                prior[(row["scenario"], row["method"], int(row["episode"]))] = row
    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running"})
    metrics, pairs, targets, time_rows = [], [], [], []
    replay_errors = []
    for si, (sid, scenario) in enumerate(metadata["scenarios"].items()):
        seed = metadata["world_seeds"]["evaluation"][sid]
        world = r1.make_data(cfg, scenario, seed)
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        results = {m: replay(cfg, world, rates, m, chosen[m]["parameters"]) for m in METHODS}
        for m, result in results.items():
            for i in range(cfg.episodes):
                old = prior[(sid, m, i)]
                for name, field in (("proxy_pass_rate", "passed"), ("accuracy", "correct")):
                    err = abs(float(result[field][i].mean()) - float(old[name]))
                    if err > 1e-12:
                        replay_errors.append((sid, m, i, name, err))
        if replay_errors:
            raise RuntimeError(f"round-7 replay mismatch: {replay_errors[:3]}")
        for widx, (wname, start, stop) in enumerate(WINDOWS):
            for m, result in results.items():
                group = result["target"][:, start:stop]
                metrics.append({"scenario": sid, "window": wname, "start": start, "stop": stop,
                    "method": m, "episodes": cfg.episodes, "pass_rate": float(result["passed"][:, start:stop].mean()),
                    "accuracy": float(result["correct"][:, start:stop].mean()),
                    "eta": float(result["eta"][:, start:stop].mean()),
                    "abs_z": float(np.abs(result["prior_z"][:, start:stop]).mean()),
                    "brier": float(result["brier"][:, start:stop].mean()),
                    "abs_memory_update": float(result["memory_delta"][:, start:stop].mean()),
                    "abs_z_above_0_1": float((np.abs(result["prior_z"][:, start:stop]) > .1).mean())})
                for f, name in enumerate(sim.OPERATIONS):
                    mask = group == f
                    c = result["correct"][:, start:stop]
                    b = result["passed"][:, start:stop]
                    targets.append({"scenario": sid, "window": wname, "method": m, "target": name,
                        "step_count": int(mask.sum()), "correct_count": int((c * mask).sum()),
                        "pass_count": int((b * mask).sum()), "correct_but_failed_count": int((mask * c * (1-b)).sum())})
            a, b = results[METHODS[0]], results[METHODS[1]]
            for field in ("passed", "correct", "brier", "memory_delta"):
                d = a[field][:, start:stop].mean(axis=1) - b[field][:, start:stop].mean(axis=1)
                mean, lo, hi = mean_ci(d, 71320261127 + 100*si + 10*widx + len(field), args.bootstrap)
                pairs.append({"scenario": sid, "window": wname, "field": field,
                    "difference": mean, "ci_low": lo, "ci_high": hi,
                    "episodes": cfg.episodes, "bootstrap_reps": args.bootstrap})
            metrics[-2]["paired_action_disagreement"] = float((a["action"][:, start:stop] != b["action"][:, start:stop]).mean())
            metrics[-1]["paired_action_disagreement"] = metrics[-2]["paired_action_disagreement"]
        for t in range(cfg.horizon):
            a, b = results[METHODS[0]], results[METHODS[1]]
            time_rows.append({"scenario": sid, "t": t,
                "signed_pass": float(a["passed"][:, t].mean()), "matched_pass": float(b["passed"][:, t].mean()),
                "pass_difference": float(a["passed"][:, t].mean()-b["passed"][:, t].mean()),
                "signed_eta": float(a["eta"][:, t].mean()),
                "signed_abs_z": float(np.abs(a["prior_z"][:, t]).mean()),
                "action_disagreement": float((a["action"][:, t] != b["action"][:, t]).mean())})
        print(f"replayed and checked {sid}", flush=True)
    sim.write_rows(args.out / "window_metrics.csv", metrics)
    sim.write_rows(args.out / "window_paired_bootstrap.csv", pairs)
    sim.write_rows(args.out / "target_counts.csv", targets)
    sim.write_rows(args.out / "step_metrics.csv", time_rows)
    r1.write_json(args.out / "metadata.json", {"source": str(SOURCE), "source_hashes": {
        "metadata": r1.file_hash(SOURCE / "metadata.json"), "selected": r1.file_hash(SOURCE / "selected_parameters.json"),
        "episode_metrics": r1.file_hash(SOURCE / "evaluation_episode_metrics.csv")},
        "code_sha256": r1.file_hash(Path(__file__)), "original_world_seeds": metadata["world_seeds"]["evaluation"],
        "config": asdict(cfg), "windows_half_open": WINDOWS, "method_parameters": {m: chosen[m]["parameters"] for m in METHODS},
        "bootstrap_reps": args.bootstrap, "independent_unit": "paired episode within scenario",
        "replay_check": "all per-episode round-7 pass and accuracy values match to 1e-12",
        "caveat": "descriptive on-policy states and actions, not causal mediation",
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__})
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
