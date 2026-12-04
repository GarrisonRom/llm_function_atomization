#!/usr/bin/env python3
"""One-update counterfactual on frozen round-7 dynamic-policy histories.

At each step, hold the entire pre-update history, action, and feedback fixed;
intervene only on that step's eta, then compare the two next-step actions under
the same next observation and random draws. The counterfactual does not alter
the actual trajectory and does not claim a long-run mediation decomposition.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import compare_literature as comp
import iterative_tune_round1 as r1
import simulate as sim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "run_20261127_round7"
WINDOWS = {"all_next": (1, 120), "pre_next": (30, 60),
           "immediate_next": (60, 70), "post_early_next": (70, 90), "post_late_next": (90, 120)}


def ci(diff, seed, reps):
    rng = np.random.default_rng(seed)
    n = len(diff)
    bs = np.empty(reps)
    for start in range(0, reps, 64):
        stop = min(reps, start+64)
        bs[start:stop] = diff[rng.integers(0, n, size=(stop-start, n))].mean(axis=1)
    return float(diff.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def intervention(cfg, world, rates, params, fixed_eta):
    goals, obs, _, ua, uo = world
    e, h = cfg.episodes, cfg.horizon
    rows = np.arange(e)
    p, z = np.zeros((e, 4, 4)), np.zeros((e, 4, 4))
    dyn_next = np.empty((e, h-1), dtype=np.int8)
    fix_next = np.empty((e, h-1), dtype=np.int8)
    dyn_pass = np.empty((e, h-1), dtype=np.int8)
    fix_pass = np.empty((e, h-1), dtype=np.int8)
    cur_eta = np.empty((e, h-1), dtype=np.float32)
    for t in range(h-1):
        s, target = obs[:, t], goals[:, t]
        action = comp.categorical_softmax(p[rows, s] / params["temperature"], ua[:, t], 1.)
        p0, z0 = p[rows, s, action].copy(), z[rows, s, action].copy()
        b = (action == target) & (uo[:, t] < rates[target])
        eta = np.clip(params["eta0"] + params["kappa"] * np.abs(z0), .02, .95)
        updated_dynamic = (1-eta)*p0 + eta*(2*b-1)
        updated_fixed = (1-fixed_eta)*p0 + fixed_eta*(2*b-1)
        z[rows, s, action] = .8*z0 + .2*(b-(p0+1)/2)
        p[rows, s, action] = updated_dynamic
        s_next = obs[:, t+1]
        future_dynamic_scores = p[rows, s_next].copy()
        future_fixed_scores = future_dynamic_scores.copy()
        same_obs = s_next == s
        future_fixed_scores[rows[same_obs], action[same_obs]] = updated_fixed[same_obs]
        a1 = comp.categorical_softmax(future_dynamic_scores / params["temperature"], ua[:, t+1], 1.)
        a0 = comp.categorical_softmax(future_fixed_scores / params["temperature"], ua[:, t+1], 1.)
        nxt_target = goals[:, t+1]
        dyn_next[:, t], fix_next[:, t] = a1, a0
        dyn_pass[:, t] = (a1 == nxt_target) & (uo[:, t+1] < rates[nxt_target])
        fix_pass[:, t] = (a0 == nxt_target) & (uo[:, t+1] < rates[nxt_target])
        cur_eta[:, t] = eta
    return dyn_next, fix_next, dyn_pass, fix_pass, cur_eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "run_20261127_round7_one_step")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    if args.out.exists() or args.bootstrap < 100:
        raise ValueError("output exists or bootstrap too small")
    old = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    selected = json.loads((SOURCE / "selected_parameters.json").read_text(encoding="utf-8"))
    for file in (Path(r1.__file__), Path(comp.__file__), Path(sim.__file__)):
        if r1.file_hash(file) != old["code_sha256"][file.name]:
            raise ValueError(f"source changed: {file.name}")
    proxy = sim.load_historical_proxy()
    if proxy["sha256"] != old["historical_proxy"]["sha256"]:
        raise ValueError("proxy changed")
    rates_proxy = np.array([proxy["counts"][op]["rate"] for op in sim.OPERATIONS])
    cfg = sim.Config(**old["stage_configs"]["evaluation"])
    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running"})
    output = []
    for index, (sid, scenario) in enumerate(old["scenarios"].items()):
        seed = old["world_seeds"]["evaluation"][sid]
        world = r1.make_data(cfg, scenario, seed)
        rates = rates_proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        a, c, b1, b0, etas = intervention(cfg, world, rates, selected["signed_rate"]["parameters"],
                                           selected["matched_signed"]["parameters"]["eta"])
        for wi, (name, (start, stop)) in enumerate(WINDOWS.items()):
            sl = slice(start-1, stop-1)  # columns index current t; windows index next t+1
            delta = (b1[:, sl].astype(float)-b0[:, sl].astype(float)).mean(axis=1)
            d, lo, hi = ci(delta, seed + 9000 + wi, args.bootstrap)
            out1, out0 = b1[:, sl], b0[:, sl]
            output.append({"scenario": sid, "next_window": name, "start": start, "stop": stop,
                "episodes": cfg.episodes, "opportunities": int(out1.size), "different_next_actions": int((a[:, sl] != c[:, sl]).sum()),
                "dynamic_wins": int(((out1 == 1) & (out0 == 0)).sum()),
                "fixed_wins": int(((out1 == 0) & (out0 == 1)).sum()),
                "pass_difference": d, "ci_low": lo, "ci_high": hi,
                "dynamic_mean_eta": float(etas[:, sl].mean()), "fixed_eta": selected["matched_signed"]["parameters"]["eta"],
                "bootstrap_reps": args.bootstrap})
        print(f"one-step {sid}", flush=True)
    sim.write_rows(args.out / "one_step_results.csv", output)
    r1.write_json(args.out / "metadata.json", {"source": str(SOURCE),
        "source_metadata_sha256": r1.file_hash(SOURCE / "metadata.json"),
        "code_sha256": r1.file_hash(Path(__file__)), "world_seeds": old["world_seeds"]["evaluation"],
        "method": "one current-step eta intervention on identical dynamic-policy prehistory; compare one-step future outcome",
        "reference": "global matched rate from independent round-7 calibration",
        "windows_index_next_step_half_open": WINDOWS, "independent_unit": "episode",
        "future_observables": "used only for retrospective diagnosis; unavailable to policy",
        "limitation": "not a long-run trajectory effect or general causal mediation"})
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
