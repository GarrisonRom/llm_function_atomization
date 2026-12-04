#!/usr/bin/env python3
"""Compare dynamic and matched-temperature actions on all frozen robustness episodes."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import iterative_tune_round1 as r1
import iterative_tune_round2 as r2
import simulate as sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path(__file__).parent / "run_20261127_robustness")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_action_diagnostic")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise ValueError("bootstrap must be >=100")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    status = json.loads((args.source / "status.json").read_text(encoding="utf-8"))
    meta = json.loads((args.source / "metadata.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("source run is incomplete")
    for path in (Path(r1.__file__), Path(r2.__file__), Path(sim.__file__)):
        if meta["code_sha256"][path.name] != r1.file_hash(path):
            raise ValueError(f"source code changed: {path}")
    original = pd.read_csv(args.source / "episode_metrics.csv")
    trace = pd.read_csv(args.source / "sample_traces.csv")
    historical = sim.load_historical_proxy()
    if historical["sha256"] != meta["historical_proxy"]["sha256"]:
        raise ValueError("historical proxy changed")
    rates_proxy = np.array([historical["counts"][op]["rate"] for op in sim.OPERATIONS])
    cfg = sim.Config(**meta["config"])
    args.out.mkdir(parents=True, exist_ok=True)
    r1.write_json(args.out / "status.json", {"state": "running"})
    summaries, records, trace_summaries = [], [], []
    for scenario_id, scenario in meta["scenarios"].items():
        world = r1.make_data(cfg, scenario, int(meta["world_seeds"][scenario_id]))
        rates = rates_proxy if scenario["outcome_mode"] == "historical_sft_proxy" else np.ones(4)
        by_method = {}
        for method in ("adaptive_temperature", "matched_temperature"):
            by_method[method] = r2.run(cfg, scenario, method, [meta["parameters"][method]], world,
                                       rates, keep_actions=True)
            previous = original[(original.scenario == scenario_id) & (original.method == method)].sort_values("episode")
            if len(previous) != cfg.episodes or not np.allclose(
                previous.proxy_pass_rate.to_numpy(), by_method[method]["proxy_pass_rate"][0], rtol=0, atol=1e-12
            ):
                raise AssertionError(f"episode-level pass rates differ from source: {scenario_id}/{method}")
        differs = by_method["adaptive_temperature"]["actions"][0] != by_method["matched_temperature"]["actions"][0]
        rate = differs.mean(axis=1)
        any_diff = differs.any(axis=1)
        first = np.where(any_diff, differs.argmax(axis=1), cfg.horizon)
        lo, hi = sim.percentile_ci(rate, np.random.default_rng(int(meta["world_seeds"][scenario_id]) + 867), args.bootstrap)
        summaries.append({"scenario": scenario_id, "episodes": cfg.episodes, "horizon": cfg.horizon,
                          "mean_action_disagreement_fraction": float(rate.mean()), "ci95_low": lo, "ci95_high": hi,
                          "episodes_with_any_disagreement_fraction": float(any_diff.mean()),
                          "total_disagreeing_actions": int(differs.sum()),
                          "total_actions": int(cfg.episodes * cfg.horizon)})
        for i in range(cfg.episodes):
            records.append({"scenario": scenario_id, "episode": i, "disagreement_fraction": float(rate[i]),
                            "any_disagreement": int(any_diff[i]), "first_disagreement_step_censored": int(first[i])})
        rows = trace[(trace.scenario == scenario_id) & (trace.method == "adaptive_temperature")]
        max_probs = []
        for row in rows.itertuples():
            z = np.array(json.loads(row.action_scores), dtype=float) / float(row.temperature)
            weights = np.exp(z - z.max())
            max_probs.append(float(weights.max() / weights.sum()))
        trace_summaries.append({"scenario": scenario_id, "episodes": 1, "steps": len(max_probs),
                                "fraction_max_probability_ge_099": float(np.mean(np.array(max_probs) >= .99)),
                                "mean_max_probability": float(np.mean(max_probs))})
        print(f"action diagnostic completed {scenario_id}", flush=True)
    sim.write_rows(args.out / "summary.csv", summaries)
    sim.write_rows(args.out / "episodes.csv", records)
    sim.write_rows(args.out / "one_trace_probability_diagnostic.csv", trace_summaries)
    r1.write_json(args.out / "metadata.json", {"source_metadata_sha256": r1.file_hash(args.source / "metadata.json"),
                 "source_episodes_sha256": r1.file_hash(args.source / "episode_metrics.csv"),
                 "script_sha256": r1.file_hash(Path(__file__)), "bootstrap": args.bootstrap,
                 "check": "all rerun episode pass rates agree with the source for both policies",
                 "probability_diagnostic_scope": "one recorded episode per scenario, not the complete set"})
    r1.write_json(args.out / "status.json", {"state": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"state": "complete", "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
