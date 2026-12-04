#!/usr/bin/env python3
"""Round 8: compare a thresholded feedback-memory rate with matched controls.

See ROUND8_MECHANISM_AND_DESIGN.md for equations, grids and pseudocode.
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
TUNED = ("gated", "signed", "fixed", "kuremoto_adapted", "ucb1", "q_softmax")
METHODS = (*TUNED, "ungated_same_params", "matched_global_gated", "matched_scene_gated",
           "matched_global_signed", "matched_scene_signed")
WINDOWS = {"all": (0, 120), "pre": (30, 60), "immediate": (60, 70),
           "post_early": (70, 90), "post_late": (90, 120)}
STAGE_SEEDS = {"pilot": 2026112731, "calibration": 2026112732,
               "dev": 2026112733, "evaluation": 2026112734}


def grid(method):
    if method == "gated":
        return [{"eta0": e, "kappa": k, "tau": tau, "temperature": t}
                for e in (.2, .5, .75) for k in (.5, 2.) for tau in (.1, .2)
                for t in (.003125, .0125)]
    if method == "signed":
        return [{"eta0": e, "kappa": k, "temperature": t}
                for e in (.05, .2, .5, .75) for k in (.5, 2., 4.)
                for t in (.003125, .0125)]
    if method == "fixed":
        return [{"eta": e, "temperature": t} for e in (.1, .35, .5, .75, .9, .95)
                for t in (.003125, .00625, .0125, .025)]
    if method == "kuremoto_adapted":
        return [{"weight": w, "temperature": t} for w in (.5, 2., 8., 16.)
                for t in (.003125, .0125, .05, .1, .2, .4)]
    if method == "ucb1":
        return r1.param_grid("ucb1")
    if method == "q_softmax":
        return r1.param_grid("q_softmax")
    raise ValueError(f"unknown method {method}")


def memory(cfg, method, configs, world, rates):
    if method not in ("gated", "signed", "fixed") or not configs:
        raise ValueError("invalid memory policy or no configurations")
    for x in configs:
        if x["temperature"] <= 0 or not np.isfinite(x["temperature"]):
            raise ValueError("temperature must be finite and positive")
        if method == "fixed":
            if not .02 <= x["eta"] <= .95:
                raise ValueError("fixed eta out of range")
        elif not (.02 <= x["eta0"] <= .95 and 0 <= x["kappa"] and
                  np.isfinite(x["kappa"]) and 0 <= x.get("tau", 0.) <= 1.):
            raise ValueError("dynamic parameter out of range")
    goals, obs, _, ua, uo = world
    k, e, h = len(configs), cfg.episodes, cfg.horizon
    if goals.shape != (e, h + 1) or obs.shape != (e, h + 1) or ua.shape != (e, h) or uo.shape != (e, h):
        raise ValueError("world shapes inconsistent")
    if rates.shape != (4,) or np.any((rates < 0) | (rates > 1)) or not np.isfinite(rates).all():
        raise ValueError("invalid rates")
    n = k * e
    rows = np.arange(n)
    eps = np.tile(np.arange(e), k)
    cs = np.repeat(np.arange(k), e)
    params = {key: np.asarray([x.get(key, 0.) for x in configs], dtype=float)[cs]
              for key in {key for x in configs for key in x}}
    p = np.zeros((n, 4, 4))
    z = np.zeros((n, 4, 4))
    actions = np.empty((n, h), dtype=np.int8)
    etas = np.empty((n, h), dtype=np.float32)
    abs_z = np.empty((n, h), dtype=np.float32)
    for t in range(h):
        s, target = obs[eps, t], goals[eps, t]
        action = comp.categorical_softmax(p[rows, s] / params["temperature"][:, None], ua[eps, t], 1.)
        p0, z0 = p[rows, s, action].copy(), z[rows, s, action].copy()
        if method == "fixed":
            eta = params["eta"]
        else:
            tau = params["tau"] if method == "gated" else 0.
            eta = np.clip(params["eta0"] + params["kappa"] * np.maximum(np.abs(z0) - tau, 0.), .02, .95)
        passed = (action == target) & (uo[eps, t] < rates[target])
        d = passed - (p0 + 1.) / 2.
        p[rows, s, action] = (1. - eta) * p0 + eta * (2. * passed - 1.)
        z[rows, s, action] = .8 * z0 + .2 * d
        actions[:, t], etas[:, t], abs_z[:, t] = action, eta, np.abs(z0)
    return make_result(actions.reshape(k, e, h), world, rates,
                       etas.reshape(k, e, h), abs_z.reshape(k, e, h))


def make_result(actions, world, rates, etas=None, abs_z=None):
    goals, _, _, _, uo = world
    correct = actions == goals[None, :, :-1]
    passed = correct & (uo[None, :, :] < rates[goals[None, :, :-1]])
    k, e, h = actions.shape
    out = {"actions": actions, "passed": passed, "correct": correct}
    if etas is None:
        etas = np.full((k, e, h), np.nan, dtype=np.float32)
        abs_z = np.full((k, e, h), np.nan, dtype=np.float32)
    for label, (start, end) in WINDOWS.items():
        out[f"{label}_pass"] = passed[:, :, start:end].mean(axis=2)
        out[f"{label}_accuracy"] = correct[:, :, start:end].mean(axis=2)
    if not np.isnan(etas).all():
        out["mean_eta"] = etas.mean(axis=2)
        out["mean_abs_z"] = abs_z.mean(axis=2)
    else:
        out["mean_eta"] = np.full((k, e), np.nan)
        out["mean_abs_z"] = np.full((k, e), np.nan)
    return out


def run(cfg, scenario, method, configs, world, rates):
    if method in ("gated", "signed", "fixed"):
        return memory(cfg, method, configs, world, rates)
    legacy_method = {"kuremoto_adapted": "local_gate", "ucb1": "ucb1", "q_softmax": "q_softmax"}[method]
    result = r1.run_method(cfg, scenario, legacy_method, configs, world, rates, keep_actions=True)
    return make_result(result["actions"], world, rates)


def paired_ci(diff, rng_seed, reps):
    rng = np.random.default_rng(rng_seed)
    n = len(diff)
    bs = np.empty(reps)
    for s in range(0, reps, 64):
        e = min(reps, s + 64)
        bs[s:e] = diff[rng.integers(0, n, (e-s, n))].mean(axis=1)
    return float(diff.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def macro_ci(diffs_by_scene, rng_seed, reps):
    """Resample episode jointly across the two modes sharing a base world."""
    rng = np.random.default_rng(rng_seed)
    groups = {}
    for sid, v in diffs_by_scene.items():
        groups.setdefault(sid.split("__", 1)[0], []).append(v)
    if len(groups) != 4 or any(len(v) != 2 for v in groups.values()):
        raise ValueError("expected four base worlds each with two paired modes")
    groups = [np.mean(np.stack(v), axis=0) for _, v in sorted(groups.items())]
    bs = np.zeros(reps)
    for group in groups:
        for s in range(0, reps, 64):
            e = min(reps, s + 64)
            bs[s:e] += group[rng.integers(0, len(group), (e-s, len(group)))].mean(axis=1) / 4.
    point = np.mean([x.mean() for x in groups])
    return float(point), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "run_20261127_round8")
    ap.add_argument("--pilot-episodes", type=int, default=512)
    ap.add_argument("--calibration-episodes", type=int, default=512)
    ap.add_argument("--dev-episodes", type=int, default=2048)
    ap.add_argument("--evaluation-episodes", type=int, default=4096)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    if args.bootstrap < 100 or min(args.pilot_episodes, args.calibration_episodes,
                                    args.dev_episodes, args.evaluation_episodes) < 2:
        raise ValueError("invalid number of episodes or bootstrap samples")
    if args.out.exists():
        raise FileExistsError(args.out)
    if json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))["state"] != "complete":
        raise ValueError("round 7 incomplete")
    prev = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    for path in (Path(r1.__file__), Path(sim.__file__), Path(comp.__file__)):
        if r1.file_hash(path) != prev["code_sha256"][path.name]:
            raise ValueError(f"source changed: {path.name}")
    historical = sim.load_historical_proxy()
    if historical["sha256"] != prev["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy file changed")
    scenario_map = {f"{name}__{mode}": {**s, "outcome_mode": mode}
                    for name, s in sim.BASE_SCENARIOS.items()
                    for mode in ("ideal_correct", "historical_sft_proxy")}
    counts = {"pilot": args.pilot_episodes, "calibration": args.calibration_episodes,
              "dev": args.dev_episodes, "evaluation": args.evaluation_episodes}
    cfgs = {stage: sim.Config(episodes=counts[stage], horizon=120, seed=seed, bootstrap=args.bootstrap)
            for stage, seed in STAGE_SEEDS.items()}
    world_seeds = {stage: {sid: r1.world_seed(seed, sid.split("__", 1)[0]) for sid in scenario_map}
                   for stage, seed in STAGE_SEEDS.items()}
    seed_sets = [set(x.values()) for x in world_seeds.values()]
    if any(a & b for i, a in enumerate(seed_sets) for b in seed_sets[i+1:]):
        raise ValueError("stage world seeds overlap")
    grids = {m: grid(m) for m in TUNED}
    if any(len(x) != 24 for x in grids.values()):
        raise ValueError("all tuned methods require 24 configurations")
    proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS])
    args.out.mkdir(parents=True, exist_ok=False)
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "pilot"})
    pilot_rows = []
    scores = {m: np.zeros(24) for m in TUNED}
    for sid, scenario in scenario_map.items():
        cfg = cfgs["pilot"]
        world = r1.make_data(cfg, scenario, world_seeds["pilot"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        for method in TUNED:
            result = run(cfg, scenario, method, grids[method], world, rates)
            means = result["all_pass"].mean(axis=1)
            scores[method] += means / len(scenario_map)
            for index, value in enumerate(means):
                pilot_rows.append({"scenario": sid, "method": method, "index": index,
                    "parameters": json.dumps(grids[method][index], sort_keys=True),
                    "pass_rate": float(value), "episodes": cfg.episodes, "world_seed": world_seeds["pilot"][sid]})
        print(f"pilot {sid}", flush=True)
    sim.write_rows(args.out / "pilot_config_results.csv", pilot_rows)
    selected = {m: {"index": int(np.argmax(scores[m])), "parameters": grids[m][int(np.argmax(scores[m]))],
                    "pilot_macro_pass": float(np.max(scores[m]))} for m in TUNED}
    gated_params = selected["gated"]["parameters"]
    selected["ungated_same_params"] = {"parameters": {k: v for k, v in gated_params.items() if k != "tau"},
                                       "source": "same eta0/kappa/temperature, tau=0"}
    calibration_rows = []
    scene_rates = {m: {} for m in ("gated", "signed")}
    r1.write_json(args.out / "status.json", {"state": "running", "stage": "calibration"})
    for sid, scenario in scenario_map.items():
        cfg = cfgs["calibration"]
        world = r1.make_data(cfg, scenario, world_seeds["calibration"][sid])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        for method in ("gated", "signed"):
            result = run(cfg, scenario, method, [selected[method]["parameters"]], world, rates)
            eta = float(result["mean_eta"].mean())
            scene_rates[method][sid] = eta
            calibration_rows.append({"method": method, "scenario": sid, "mean_eta": eta,
                                     "world_seed": world_seeds["calibration"][sid], "episodes": cfg.episodes})
        print(f"calibration {sid}", flush=True)
    sim.write_rows(args.out / "calibration_rate.csv", calibration_rows)
    for method in ("gated", "signed"):
        t = selected[method]["parameters"]["temperature"]
        selected[f"matched_global_{method}"] = {"parameters": {"eta": float(np.mean(list(scene_rates[method].values()))),
                                                                 "temperature": t},
                                                  "source": "independent calibration, 8-scenario macro mean"}
        selected[f"matched_scene_{method}"] = {"parameters_by_scenario": {sid: {"eta": eta, "temperature": t}
                                                                             for sid, eta in scene_rates[method].items()},
                                                 "source": "independent calibration per scenario; diagnostic"}
    r1.write_json(args.out / "selected_parameters.json", selected)
    summary_metrics = tuple(f"{w}_{m}" for w in WINDOWS for m in ("pass", "accuracy")) + ("mean_eta", "mean_abs_z")
    comparisons = tuple(m for m in METHODS if m != "gated")
    pair_metrics = ("all_pass", "all_accuracy", "immediate_pass", "post_late_pass")
    for stage in ("dev", "evaluation"):
        cfg = cfgs[stage]
        r1.write_json(args.out / "status.json", {"state": "running", "stage": stage})
        metrics, pairs, macro = [], [], []
        all_differences = {(m, metric): {} for m in comparisons for metric in ("all_pass", "all_accuracy")}
        with (args.out / f"{stage}_episode_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["scenario", "method", "episode", *summary_metrics])
            writer.writeheader()
            for si, (sid, scenario) in enumerate(scenario_map.items()):
                world = r1.make_data(cfg, scenario, world_seeds[stage][sid])
                rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
                results = {}
                for method in METHODS:
                    if method == "ungated_same_params":
                        engine, params = "signed", selected[method]["parameters"]
                    elif method.startswith("matched_scene_"):
                        engine, params = "fixed", selected[method]["parameters_by_scenario"][sid]
                    elif method.startswith("matched_global_"):
                        engine, params = "fixed", selected[method]["parameters"]
                    else:
                        engine, params = method, selected[method]["parameters"]
                    result = run(cfg, scenario, engine, [params], world, rates)
                    results[method] = result
                    for metric in summary_metrics:
                        x = result[metric][0]
                        finite = x[np.isfinite(x)]
                        metrics.append({"scenario": sid, "method": method, "metric": metric,
                                        "mean": float(finite.mean()) if finite.size else math.nan,
                                        "valid_episodes": int(finite.size), "episodes": cfg.episodes})
                    for i in range(cfg.episodes):
                        writer.writerow({"scenario": sid, "method": method, "episode": i,
                                         **{metric: float(result[metric][0, i]) for metric in summary_metrics}})
                for mi, baseline in enumerate(comparisons):
                    for qi, metric in enumerate(pair_metrics):
                        d = results["gated"][metric][0] - results[baseline][metric][0]
                        seed = world_seeds[stage][sid] + 5000 + mi * 10 + qi
                        diff, lo, hi = paired_ci(d, seed, args.bootstrap)
                        pairs.append({"scenario": sid, "candidate": "gated", "baseline": baseline,
                                      "metric": metric, "difference": diff, "ci_low": lo, "ci_high": hi,
                                      "episodes": cfg.episodes, "bootstrap_seed": seed, "bootstrap_reps": args.bootstrap})
                        if (baseline, metric) in all_differences:
                            all_differences[baseline, metric][sid] = d
                print(f"{stage} {sid}", flush=True)
        for mi, baseline in enumerate(comparisons):
            for qi, metric in enumerate(("all_pass", "all_accuracy")):
                seed = STAGE_SEEDS[stage] + 100000 + mi*10 + qi
                diff, lo, hi = macro_ci(all_differences[baseline, metric], seed, args.bootstrap)
                macro.append({"candidate": "gated", "baseline": baseline, "metric": metric,
                              "difference": diff, "ci_low": lo, "ci_high": hi,
                              "base_scenarios": 4, "modes_per_base": 2, "episodes_per_base": cfg.episodes,
                              "bootstrap_seed": seed, "bootstrap_reps": args.bootstrap})
        sim.write_rows(args.out / f"{stage}_metrics.csv", metrics)
        sim.write_rows(args.out / f"{stage}_pairs.csv", pairs)
        sim.write_rows(args.out / f"{stage}_macro_pairs.csv", macro)
    metadata = {"methods": METHODS, "grids": grids, "selected": selected,
        "stage_configs": {stage: asdict(cfg) for stage, cfg in cfgs.items()}, "stage_base_seeds": STAGE_SEEDS,
        "world_seeds": world_seeds, "scenarios": scenario_map, "historical_proxy": historical,
        "source_round7_metadata_sha256": r1.file_hash(SOURCE / "metadata.json"),
        "source_diagnostic_metadata_sha256": r1.file_hash(ROOT / "run_20261127_round7_mechanism" / "metadata.json"),
        "code_sha256": {x.name: r1.file_hash(x) for x in (Path(__file__), Path(r1.__file__), Path(sim.__file__), Path(comp.__file__))},
        "windows_half_open": WINDOWS, "independent_unit": "paired episode within each base world",
        "macro_bootstrap": "resample episodes jointly across two modes of each base world; independent across four base worlds",
        "match_note": "per-scenario match uses scenario identity and is a diagnostic control",
        "bootstrap_reps": args.bootstrap, "python": sys.version, "platform": platform.platform(), "numpy": np.__version__}
    r1.write_json(args.out / "metadata.json", metadata)
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out), "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
