#!/usr/bin/env python3
"""Round 6: signed versus absolute prediction-deviation memory rates."""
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
import iterative_tune_round2 as r2
import simulate as sim


TUNED = ("signed_rate", "dynamic_rate", "fixed_rate")
FROZEN = ("ema_only", "ema_ucb", "ucb1", "hybrid_fixed")
METHODS = (*TUNED, "matched_signed", "matched_dynamic", *FROZEN)


def grid(method):
    if method in ("dynamic_rate", "signed_rate"):
        return [{"eta0": e, "kappa": k, "temperature": t} for e in (.05, .1, .2)
                for k in (.25, .5, 1., 2.) for t in (.003125, .0125)]
    if method == "fixed_rate":
        return [{"eta": e, "temperature": t} for e in (.05, .1, .2, .35, .5, .75)
                for t in (.003125, .00625, .0125, .025)]
    raise ValueError(method)


def run(cfg, scenario, method, configs, world, rates, keep_actions=False, keep_trace=False):
    if method not in ("signed_rate", "dynamic_rate", "fixed_rate", "matched_signed", "matched_dynamic") or not configs:
        raise ValueError("invalid method or empty configurations")
    for p in configs:
        if not np.isfinite(p["temperature"]) or p["temperature"] <= 0:
            raise ValueError("temperature must be positive")
        if method in ("dynamic_rate", "signed_rate"):
            if not 0.02 <= p["eta0"] <= .95 or not np.isfinite(p["kappa"]) or p["kappa"] < 0:
                raise ValueError("invalid dynamic eta0/kappa")
        elif not 0.02 <= p["eta"] <= .95:
            raise ValueError("eta outside [0.02,0.95]")
    if cfg.episodes < 2 or cfg.horizon < 16:
        raise ValueError("need >=2 episodes and horizon >=16")
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("invalid rate vector")
    goals, obs, ue, ua, uo = world
    k, e, h = len(configs), cfg.episodes, cfg.horizon
    if goals.shape != (e, h + 1) or obs.shape != (e, h + 1) or any(x.shape != (e, h) for x in (ue, ua, uo)):
        raise ValueError("invalid world shape")
    n = k * e
    rows = np.arange(n)
    ep = np.tile(np.arange(e), k)
    ci = np.repeat(np.arange(k), e)
    pars = {key: np.array([p.get(key, 0) for p in configs], dtype=float)[ci]
            for key in {key for p in configs for key in p}}
    p = np.zeros((n, 4, 4))
    u = np.zeros((n, 4, 4))
    pass_sum, acc_sum, post_sum, eta_sum = (np.zeros(n) for _ in range(4))
    actions = np.empty((n, h), dtype=np.int8) if keep_actions else None
    traces = []
    for t in range(h):
        state, target = obs[ep, t], goals[ep, t]
        scores = p[rows, state]
        action = comp.categorical_softmax(scores / pars["temperature"][:, None], ua[ep, t], 1.)
        old_p, old_u = p[rows, state, action].copy(), u[rows, state, action].copy()
        eta = np.clip(pars["eta0"] + pars["kappa"] * np.abs(old_u), .02, .95) if method in ("dynamic_rate", "signed_rate") else pars["eta"]
        correct = action == target
        passed = correct & (uo[ep, t] < rates[target])
        prediction = (old_p + 1.) / 2.
        surprise = passed - prediction if method == "signed_rate" else np.abs(passed - prediction)
        p[rows, state, action] = (1. - eta) * old_p + eta * (2. * passed - 1.)
        u[rows, state, action] = .8 * old_u + .2 * surprise
        pass_sum += passed
        acc_sum += correct
        eta_sum += eta
        if t >= h // 2:
            post_sum += correct
        if actions is not None:
            actions[:, t] = action
        if keep_trace:
            if k != 1:
                raise ValueError("one config required for trace")
            traces.append({"t": t, "target": sim.OPERATIONS[int(target[0])],
                           "observation": sim.OPERATIONS[int(state[0])], "action": sim.OPERATIONS[int(action[0])],
                           "correct": int(correct[0]), "simulated_pass": int(passed[0]),
                           "prior_feedback": float(old_p[0]), "prior_surprise_state": float(old_u[0]),
                           "predicted_pass": float(prediction[0]), "surprise": float(surprise[0]),
                           "memory_rate": float(eta[0]), "updated_feedback": float(p[0, state[0], action[0]]),
                           "updated_surprise_state": float(u[0, state[0], action[0]]),
                           "temperature": float(pars["temperature"][0]),
                           "action_scores": json.dumps([float(x) for x in scores[0]])})
    shape = lambda x: x.reshape(k, e)
    result = {"proxy_pass_rate": shape(pass_sum / h), "accuracy": shape(acc_sum / h),
              "mean_reward": shape(1.25 * pass_sum / h - .25),
              "post_shift_accuracy": shape(post_sum / (h - h // 2)) if scenario["drift"] else np.full((k, e), np.nan),
              "mean_eta": shape(eta_sum / h), "trace": traces}
    if actions is not None:
        result["actions"] = actions.reshape(k, e, h)
    return result


def invariant_check():
    cfg = sim.Config(episodes=24, horizon=24)
    scenario = sim.BASE_SCENARIOS["mid_episode_mapping_shift"]
    world, rates = r1.make_data(cfg, scenario, 727), np.ones(4)
    fixed = run(cfg, scenario, "fixed_rate", [{"eta": .2, "temperature": .05}], world, rates, True)
    dyn0 = run(cfg, scenario, "dynamic_rate", [{"eta0": .2, "kappa": 0., "temperature": .05}], world, rates, True)
    signed0 = run(cfg, scenario, "signed_rate", [{"eta0": .2, "kappa": 0., "temperature": .05}], world, rates, True)
    prior = r2.run(cfg, scenario, "ema_only", [{"temperature": .05}], world, rates, True)
    if not np.array_equal(fixed["actions"], dyn0["actions"]) or not np.array_equal(fixed["actions"], signed0["actions"]) or not np.array_equal(fixed["actions"], prior["actions"]):
        raise AssertionError("zero kappa and eta=.2 must match prior fixed-rate EMA actions")
    for bad in ({"eta": -.1, "temperature": .05}, {"eta": .2, "temperature": 0.}):
        try:
            run(cfg, scenario, "fixed_rate", [bad], world, rates)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid parameters accepted")
    return {"zero_kappa_signed_and_absolute_equal_fixed": True, "fixed_eta_02_equals_previous_ema": True,
            "invalid_parameters_rejected": True, "episodes": 24, "horizon": 24, "seed": 727}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-episodes", type=int, default=512)
    ap.add_argument("--calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--source", type=Path, default=Path(__file__).parent / "run_20261127_round4")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_round6")
    args = ap.parse_args()
    if min(args.pilot_episodes, args.calibration_episodes, args.dev_episodes, args.evaluation_episodes) < 2 or args.bootstrap < 100:
        raise ValueError("invalid sample count/bootstrap")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    src_status = json.loads((args.source / "status.json").read_text(encoding="utf-8"))
    src_meta = json.loads((args.source / "metadata.json").read_text(encoding="utf-8"))
    src_selected = json.loads((args.source / "selected_parameters.json").read_text(encoding="utf-8"))
    if src_status.get("state") != "complete":
        raise ValueError("round 4 not complete")
    for source in (Path(r1.__file__), Path(r2.__file__), Path(sim.__file__), Path(comp.__file__)):
        if src_meta["code_sha256"][source.name] != r1.file_hash(source):
            raise ValueError(f"source code changed: {source}")
    historical = sim.load_historical_proxy()
    if historical["sha256"] != src_meta["historical_proxy"]["sha256"]:
        raise ValueError("proxy source changed")
    args.out.mkdir(parents=True, exist_ok=True)
    r1.write_json(args.out / "status.json", {"state": "running"})
    checks = invariant_check()
    print("invariants passed", flush=True)
    seeds0 = {"pilot": 2026112721, "calibration": 2026112722, "dev": 2026112723, "evaluation": 2026112724}
    counts = {"pilot": args.pilot_episodes, "calibration": args.calibration_episodes,
              "dev": args.dev_episodes, "evaluation": args.evaluation_episodes}
    cfgs = {key: sim.Config(episodes=counts[key], horizon=120, seed=seed, bootstrap=args.bootstrap)
            for key, seed in seeds0.items()}
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode}
                 for name, s in sim.BASE_SCENARIOS.items() for mode in ("ideal_correct", "historical_sft_proxy")}
    seeds = {stage: {name: r1.world_seed(cfg.seed, name.split("__", 1)[0]) for name in scenarios}
             for stage, cfg in cfgs.items()}
    stage_keys = list(seeds)
    for i, stage in enumerate(stage_keys):
        for other in stage_keys[i + 1:]:
            if set(seeds[stage].values()) & set(seeds[other].values()):
                raise ValueError("world seed overlap")
    proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS])
    grids = {m: grid(m) for m in TUNED}
    if any(len(g) != 24 for g in grids.values()):
        raise AssertionError("expected 24 configs per tuned method")
    scores = {m: np.zeros(24) for m in TUNED}
    pilot = []
    for sid, scenario in scenarios.items():
        cfg = cfgs["pilot"]
        world = r1.make_data(cfg, scenario, seeds["pilot"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        for method in TUNED:
            result = run(cfg, scenario, method, grids[method], world, rates)
            vals = result["proxy_pass_rate"].mean(axis=1)
            scores[method] += vals / 8
            for idx, value in enumerate(vals):
                pilot.append({"scenario": sid, "method": method, "config_index": idx,
                              "config_json": json.dumps(grids[method][idx], sort_keys=True),
                              "pilot_proxy_pass_rate": float(value), "world_seed": seeds["pilot"][sid],
                              "episodes": cfg.episodes})
        print(f"pilot completed {sid}", flush=True)
    sim.write_rows(args.out / "pilot_config_results.csv", pilot)
    selected = {m: {"config_index": int(np.argmax(scores[m])), "parameters": grids[m][int(np.argmax(scores[m]))],
                    "pilot_macro_proxy_pass_rate": float(np.max(scores[m]))} for m in TUNED}
    for method in FROZEN:
        selected[method] = {"parameters": src_selected[method]["parameters"], "source": "frozen_round4"}
    calibration = []
    for calibrated, matched in (("signed_rate", "matched_signed"), ("dynamic_rate", "matched_dynamic")):
        these = []
        for sid, scenario in scenarios.items():
            cfg = cfgs["calibration"]
            world = r1.make_data(cfg, scenario, seeds["calibration"][sid])
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            result = run(cfg, scenario, calibrated, [selected[calibrated]["parameters"]], world, rates)
            row = {"calibrated_method": calibrated, "scenario": sid, "mean_eta": float(result["mean_eta"].mean()),
                   "episodes": cfg.episodes, "world_seed": seeds["calibration"][sid]}
            calibration.append(row)
            these.append(row)
        mean_eta = float(np.mean([row["mean_eta"] for row in these]))
        selected[matched] = {"parameters": {"eta": mean_eta,
                             "temperature": selected[calibrated]["parameters"]["temperature"]},
                             "source": f"independent calibration mean update rate of {calibrated}"}
    r1.write_json(args.out / "selected_parameters.json", selected)
    sim.write_rows(args.out / "calibration_rate.csv", calibration)
    r1.write_json(args.out / "status.json", {"state": "dev_running", "pilot_and_calibration_complete": True})
    metric_names = ("proxy_pass_rate", "accuracy", "mean_reward", "post_shift_accuracy", "mean_eta")
    for stage in ("dev", "evaluation"):
        cfg = cfgs[stage]
        summaries, pairs, episodes, traces = [], [], [], []
        for sid, scenario in scenarios.items():
            world = r1.make_data(cfg, scenario, seeds[stage][sid])
            rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
            results = {}
            for method in METHODS:
                if method in FROZEN:
                    result = r2.run(cfg, scenario, method, [selected[method]["parameters"]], world, rates, keep_trace=True)
                    result["mean_eta"] = np.full((1, cfg.episodes), .2 if method in ("ema_only", "ema_ucb", "hybrid_fixed") else np.nan)
                else:
                    result = run(cfg, scenario, method, [selected[method]["parameters"]], world, rates, keep_trace=True)
                results[method] = result
                for row in result["trace"]:
                    traces.append({"scenario": sid, "method": method, "episode": 0, "trace_json": json.dumps(row, ensure_ascii=False)})
                for metric in metric_names:
                    vals = result[metric][0]
                    valid = vals[np.isfinite(vals)]
                    summaries.append({"scenario": sid, "method": method, "metric": metric,
                                      "mean": float(valid.mean()) if valid.size else math.nan,
                                      "valid_episodes": len(valid), "total_episodes": cfg.episodes})
                for i in range(cfg.episodes):
                    episodes.append({"scenario": sid, "method": method, "episode": i,
                                     **{metric: float(result[metric][0, i]) for metric in metric_names}})
            for baseline in (m for m in METHODS if m != "signed_rate"):
                for metric in ("proxy_pass_rate", "accuracy", "post_shift_accuracy"):
                    diff = results["signed_rate"][metric][0] - results[baseline][metric][0]
                    valid = diff[np.isfinite(diff)]
                    lo, hi = sim.percentile_ci(valid, np.random.default_rng(seeds[stage][sid] + 500 + len(metric)), args.bootstrap)
                    pairs.append({"scenario": sid, "candidate": "signed_rate", "baseline": baseline, "metric": metric,
                                  "mean_difference": float(valid.mean()) if valid.size else math.nan,
                                  "ci95_low": lo, "ci95_high": hi, "valid_episodes": len(valid)})
            print(f"{stage} completed {sid}", flush=True)
        sim.write_rows(args.out / f"{stage}_metrics.csv", summaries)
        sim.write_rows(args.out / f"{stage}_pairs.csv", pairs)
        sim.write_rows(args.out / f"{stage}_episode_metrics.csv", episodes)
        sim.write_rows(args.out / f"{stage}_sample_traces.csv", traces)
        r1.write_json(args.out / "status.json", {"state": f"{stage}_complete"})
    metadata = {"methods": METHODS, "parameter_grids": grids, "selected": selected,
                "stage_configs": {name: asdict(cfg) for name, cfg in cfgs.items()}, "scenarios": scenarios,
                "world_seeds": seeds, "historical_proxy": historical, "invariants": checks,
                "source_selection_sha256": r1.file_hash(args.source / "selected_parameters.json"),
                "code_sha256": {p.name: r1.file_hash(p) for p in (Path(__file__), Path(r1.__file__), Path(r2.__file__),
                                Path(sim.__file__), Path(comp.__file__))},
                "numpy": np.__version__, "python": sys.version, "platform": platform.platform(),
                "pilot_selection": "24 configurations for signed, absolute dynamic, and fixed, eight-scenario mean; first tie wins",
                "matched_control": "each dynamic model matched to a fixed memory rate with same temperature and independent calibration",
                "independent_unit": "episode, paired within scenario", "bootstrap": args.bootstrap}
    r1.write_json(args.out / "metadata.json", metadata)
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out), "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
