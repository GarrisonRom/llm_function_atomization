#!/usr/bin/env python3
"""Compare shared and specialist adapters on matching examples and costs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import summarize_paired_v0_1 as paired

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/mixed_comparison_protocol_v0_1.json"


def directory_size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    rng = np.random.default_rng(20261115)
    comparisons, costs = {}, {}
    for op in paired.OPS:
        comparisons[op] = {}
        for shared, specialist in (("mixed_sft", "sft"), ("mixed_sft_skill", "sft_skill")):
            paths = [result_root / "evaluation" / op / condition / "predictions.jsonl"
                     for condition in (shared, specialist)]
            first, second = [[json.loads(line) for line in path.open(encoding="utf8")] for path in paths]
            if [row["sample_id"] for row in first] != [row["sample_id"] for row in second]:
                raise ValueError(f"Prediction IDs differ: {op}/{shared}")
            a = [bool(row["score"]["proxy_success"]) for row in first]
            b = [bool(row["score"]["proxy_success"]) for row in second]
            comparisons[op][shared + "_minus_" + specialist] = paired.compare(a, b, rng, 10000)
            for condition in (shared, specialist):
                path = result_root / "evaluation" / op / condition / "metrics.json"
                metrics = json.loads(path.read_text(encoding="utf8"))
                costs[f"{op}/{condition}"] = {key: metrics[key] for key in
                    ("model_generations", "input_tokens", "output_tokens", "wall_seconds_batched")}
    mixed = OUTPUT / "adapters/mixed/sft"
    specialist = [OUTPUT / "adapters" / op / "sft" for op in paired.OPS]
    info = [json.loads((folder / "result.json").read_text(encoding="utf8")) for folder in specialist]
    mixed_info = json.loads((mixed / "result.json").read_text(encoding="utf8"))
    report = {"status": "complete", "split": args.split, "comparisons": comparisons, "inference_costs": costs,
              "training_and_storage": {
                  "mixed_training_seconds": mixed_info["training_seconds_excluding_loading_and_save"],
                  "specialist_total_training_seconds": sum(x["training_seconds_excluding_loading_and_save"] for x in info),
                  "mixed_optimizer_steps": mixed_info["optimizer_steps"],
                  "specialist_total_optimizer_steps": sum(x["optimizer_steps"] for x in info),
                  "mixed_adapter_bytes": directory_size(mixed / "adapter"),
                  "specialist_total_adapter_bytes": sum(directory_size(x / "adapter") for x in specialist),
                  "mixed_examples": mixed_info["examples"], "specialist_total_examples": sum(x["examples"] for x in info)},
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["Same training examples and epochs do not equal identical training order, information exposure per parameter, or tuning budgets.",
                              "One seed and no domain or random grouping baseline; this does not prove a taxonomy is optimal.",
                              "Proxy outcomes do not verify rationale semantics; the test references had prior limited assistant access.",
                              "Paired intervals resample examples, not independent model training runs."]}
    destination = OUTPUT / f"summary_mixed_{args.split}_v0_1.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("MIXED_SUMMARY_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
