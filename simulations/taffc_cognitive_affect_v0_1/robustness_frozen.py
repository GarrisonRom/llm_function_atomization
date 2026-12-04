#!/usr/bin/env python3
"""Evaluate frozen round-3 policies on previously unused environment settings."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import iterative_tune_round1 as r1
import iterative_tune_round2 as r2
import simulate as sim


ROBUST_SCENARIOS = {
    "stationary_medium": {"reliability": .70, "drift": False, "transition_noise": .08},
    "stationary_severe": {"reliability": .45, "drift": False, "transition_noise": .18},
    "shift_medium": {"reliability": .70, "drift": True, "transition_noise": .08},
    "shift_severe": {"reliability": .45, "drift": True, "transition_noise": .18},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=2026112711)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--source", type=Path, default=Path(__file__).parent / "run_20261127_round3")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_robustness")
    args = ap.parse_args()
    if args.episodes < 2 or args.seed < 0 or args.bootstrap < 100:
        raise ValueError("episodes >=2, seed >=0, bootstrap >=100 required")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.out}")
    src_status = json.loads((args.source / "status.json").read_text(encoding="utf-8"))
    src_meta = json.loads((args.source / "metadata.json").read_text(encoding="utf-8"))
    selected = json.loads((args.source / "selected_parameters.json").read_text(encoding="utf-8"))
    if src_status.get("state") != "complete":
        raise RuntimeError("round 3 source is not complete")
    if set(selected) != set(r2.METHODS):
        raise ValueError("source method set does not match the simulator")
    for p in (Path(r2.__file__), Path(r1.__file__), Path(sim.__file__)):
        if src_meta["code_sha256"].get(p.name) != r1.file_hash(p):
            raise RuntimeError(f"source code has changed: {p}")
    source_proxy = sim.load_historical_proxy()
    if src_meta["historical_proxy"]["sha256"] != source_proxy["sha256"]:
        raise RuntimeError("historical proxy source has changed since selection")
    args.out.mkdir(parents=True, exist_ok=True)
    r1.write_json(args.out / "status.json", {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    cfg = sim.Config(episodes=args.episodes, horizon=120, seed=args.seed, bootstrap=args.bootstrap)
    scenarios = {f"{name}__{mode}": {**s, "outcome_mode": mode} for name, s in ROBUST_SCENARIOS.items()
                 for mode in ("ideal_correct", "historical_sft_proxy")}
    seeds = {name: r1.world_seed(args.seed, name.split("__", 1)[0]) for name in scenarios}
    previous_seeds = {seed for stage in src_meta["world_seeds"].values() for seed in stage.values()}
    if previous_seeds & set(seeds.values()):
        raise ValueError("new world seeds overlap round 3")
    proxy = np.array([source_proxy["counts"][op]["rate"] for op in sim.OPERATIONS])
    methods = (*r2.METHODS, "matched_shuffled")
    parameters = {m: selected[m]["parameters"] for m in r2.METHODS}
    parameters["matched_shuffled"] = selected["hybrid_fixed"]["parameters"]
    metrics = ("proxy_pass_rate", "accuracy", "mean_reward", "post_shift_accuracy", "mean_temperature",
               "final_valence", "final_arousal")
    summaries, episodes, traces, pairs = [], [], [], []
    for scenario_id, scenario in scenarios.items():
        world = r1.make_data(cfg, scenario, seeds[scenario_id])
        rates = proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        results = {}
        for method in methods:
            actual = "shuffled_history" if method == "matched_shuffled" else method
            results[method] = r2.run(cfg, scenario, actual, [parameters[method]], world, rates, keep_trace=True)
            for row in results[method]["trace"]:
                traces.append({"scenario": scenario_id, "method": method, "episode": 0, **row})
            for metric in metrics:
                vals = results[method][metric][0]
                valid = vals[np.isfinite(vals)]
                summaries.append({"scenario": scenario_id, "method": method, "metric": metric,
                                  "mean": float(valid.mean()) if valid.size else math.nan,
                                  "valid_episodes": int(valid.size), "total_episodes": cfg.episodes})
            for i in range(cfg.episodes):
                episodes.append({"scenario": scenario_id, "method": method, "episode": i,
                                 **{m: float(results[method][m][0, i]) for m in metrics}})
        targets = [("adaptive_temperature", m) for m in methods if m != "adaptive_temperature"]
        targets += [("hybrid_fixed", "matched_shuffled"), ("hybrid_fixed", "ema_only"),
                    ("hybrid_fixed", "ucb1")]
        for candidate, baseline in targets:
            for metric in ("proxy_pass_rate", "accuracy", "post_shift_accuracy"):
                diff = results[candidate][metric][0] - results[baseline][metric][0]
                valid = diff[np.isfinite(diff)]
                lo, hi = sim.percentile_ci(valid, np.random.default_rng(seeds[scenario_id] + 500 + len(metric)), args.bootstrap)
                pairs.append({"scenario": scenario_id, "candidate": candidate, "baseline": baseline,
                              "metric": metric, "mean_difference": float(valid.mean()) if valid.size else math.nan,
                              "ci95_low": lo, "ci95_high": hi, "valid_episodes": len(valid)})
        print(f"new scenario evaluated {scenario_id}", flush=True)
    sim.write_rows(args.out / "metrics.csv", summaries)
    sim.write_rows(args.out / "pairs.csv", pairs)
    sim.write_rows(args.out / "episode_metrics.csv", episodes)
    sim.write_rows(args.out / "sample_traces.csv", traces)
    meta = {"config": asdict(cfg), "scenarios": scenarios, "world_seeds": seeds, "parameters": parameters,
            "source_selection_sha256": r1.file_hash(args.source / "selected_parameters.json"),
            "source_metadata_sha256": r1.file_hash(args.source / "metadata.json"),
            "historical_proxy": source_proxy, "methods": methods,
            "code_sha256": {p.name: r1.file_hash(p) for p in (Path(__file__), Path(r1.__file__),
                             Path(r2.__file__), Path(sim.__file__))},
            "control": "matched_shuffled uses exactly hybrid_fixed's temperature and weight; cyclic action-history mismatch",
            "parameter_policy": "frozen round-3 selection; no retuning on these scenarios",
            "bootstrap": "within scenario by matched independent episode, percentile, 2000 replicates"}
    r1.write_json(args.out / "metadata.json", meta)
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat(),
                                            "episode_rows": len(episodes)})
    print(json.dumps({"state": "complete", "out": str(args.out), "episode_rows": len(episodes)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
