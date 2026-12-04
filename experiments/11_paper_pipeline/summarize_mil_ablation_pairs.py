#!/usr/bin/env python3
"""Paired per-material comparisons of frozen MIL coordinate ablations."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from classify_answer_bags import atomic, group_bootstrap
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
ABL = BASE / "mil_coordinate_ablation_20261123_v0_1"
OUT = BASE / "mil_ablation_paired_source_20261123_v0_1"
CFG = {"bootstrap_seed": 20261123, "bootstrap_iterations": 2000}
CLASSES = ("produce", "judge", "choose", "change")
SEEDS = (20261122, 20261123)


def main():
    m = json.loads((ABL / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "complete" or digest(ABL / "per_answer.jsonl") != m["per_answer_sha256"]:
        raise ValueError("ablation input not complete or changed")
    rows = read_jsonl(ABL / "per_answer.jsonl")
    names = [k for k, v in json.loads((ABL / "masks.json").read_text(encoding="utf-8")).items()
             if v["kind"] == "parameter_block"]
    output = {"status": "complete", "answers": len(rows), "source_by_function": {}, "blocks": {},
              "comparison": "block minus mean of its two size-matched random masks on each answer",
              "limitations": ["exploratory confirmation set reused", "random masks match count, not removed energy",
                  "source and task family remain confounded", "intervals reflect groups and fixed models only"]}
    sources = defaultdict(list)
    for r in rows:
        sources[(r["source"], r["operation"])].append(r)
    for (source, op), subset in sorted(sources.items()):
        output["source_by_function"][source + "|" + op] = {"answers": len(subset),
            "groups": len({r["group"] for r in subset}),
            "task_family_counts": {x: sum(r["task_family"] == x for r in subset)
                                   for x in sorted({r["task_family"] for r in subset})}}
    for name in names:
        randoms = [name + "__random_" + str(s) for s in SEEDS]
        valid = [r for r in rows if all(r["masks"][n]["status"] == "ok" for n in (name, *randoms))]
        comparisons, accuracy, group = [], [], []
        for r in valid:
            y = CLASSES.index(r["operation"])
            block = r["masks"][name]
            controls = [r["masks"][n] for n in randoms]
            comparisons.append(block["delta_true_nll"] - np.mean([v["delta_true_nll"] for v in controls]))
            accuracy.append(float(np.argmax(block["probabilities"]) == y) -
                            np.mean([float(np.argmax(v["probabilities"]) == y) for v in controls]))
            group.append(r["group"])
        result = {"paired_answers": len(valid), "excluded_answers": len(rows) - len(valid),
            "delta_nll_block_minus_random": group_bootstrap(comparisons, group, CFG),
            "accuracy_block_minus_random": group_bootstrap(accuracy, group, CFG),
            "by_source_and_function": {}}
        for (source, op), subset in sorted(sources.items()):
            eligible = [r for r in subset if all(r["masks"][n]["status"] == "ok" for n in (name, *randoms))]
            if not eligible:
                continue
            y = CLASSES.index(op)
            delta = [r["masks"][name]["delta_true_nll"] -
                     np.mean([r["masks"][n]["delta_true_nll"] for n in randoms]) for r in eligible]
            values = defaultdict(list)
            for r, d in zip(eligible, delta, strict=True):
                values[r["group"]].append(d)
            result["by_source_and_function"][source + "|" + op] = {
                "answers": len(eligible), "groups": len(values),
                "group_equal_delta_nll_block_minus_random": float(np.mean([np.mean(v) for v in values.values()])),
                "baseline_correct": sum(int(np.argmax(r["baseline"]) == y) for r in eligible),
                "block_correct": sum(int(np.argmax(r["masks"][name]["probabilities"]) == y) for r in eligible)}
        output["blocks"][name] = result
    OUT.mkdir(exist_ok=False)
    atomic(OUT / "summary.json", output)
    atomic(OUT / "manifest.json", {"status": "complete", "input_manifest_sha256": digest(ABL / "manifest.json"),
                                   "script_sha256": digest(Path(__file__)), "summary_sha256": digest(OUT / "summary.json")})
    print("paired summary complete", len(rows), "answers", flush=True)


if __name__ == "__main__":
    main()
