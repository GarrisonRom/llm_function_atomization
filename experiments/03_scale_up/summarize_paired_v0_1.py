#!/usr/bin/env python3
"""Paired, sample-level comparisons for already completed evaluations."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")
PAIRS = (("base_skill", "base"), ("sft", "base"), ("sft_skill", "sft"),
         ("pair_dpo", "pair_sft"), ("nlft_auto", "nlft_matched_sft"),
         ("rule_rl", "rule_rl_sft"), ("ai_rl", "rule_rl_sft"))


def exact_p(n10, n01):
    n = n10 + n01
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
            for k in range(min(n10, n01) + 1)]
    maximum = max(logs)
    return min(1.0, 2 * math.exp(maximum) * sum(math.exp(v - maximum) for v in logs))


def compare(a, b, rng, samples):
    n = len(a)
    n10 = sum(x and not y for x, y in zip(a, b, strict=True))
    n01 = sum(y and not x for x, y in zip(a, b, strict=True))
    draws = rng.multinomial(n, [n10 / n, n01 / n, (n - n10 - n01) / n], size=samples)
    interval = np.quantile((draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975]).tolist()
    return {"n": n, "a_success": sum(a), "b_success": sum(b),
            "a_only": n10, "b_only": n01, "difference": (sum(a) - sum(b)) / n,
            "paired_bootstrap_95pct": interval, "mcnemar_exact_two_sided_p": exact_p(n10, n01)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    summary_file = OUTPUT / f"summary_{args.split}_v0_2.json"
    summary = json.loads(summary_file.read_text(encoding="utf8"))
    if summary["status"] != "complete":
        raise ValueError("Comparison requires the completed v0.2 summary")
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    rng = np.random.default_rng(20261115)
    results = {}
    for op in OPS:
        results[op] = {}
        available = summary["conditions"][op]
        for method_a, method_b in PAIRS:
            if method_a not in available or method_b not in available:
                continue
            paths = [result_root / "evaluation" / op / method / "predictions.jsonl" for method in (method_a, method_b)]
            first, second = [[json.loads(line) for line in path.open(encoding="utf8")] for path in paths]
            if [x["sample_id"] for x in first] != [x["sample_id"] for x in second]:
                raise ValueError(f"Mismatched prediction IDs: {op}/{method_a}/{method_b}")
            grouped = collections.defaultdict(list)
            for x, y in zip(first, second, strict=True):
                outcome = (bool(x["score"]["proxy_success"]), bool(y["score"]["proxy_success"]))
                grouped["overall"].append(outcome)
                grouped["stratum/" + x["stratum"]].append(outcome)
                grouped["language/" + x["language"]].append(outcome)
            results[op][f"{method_a}_minus_{method_b}"] = {
                name: compare([x[0] for x in values], [x[1] for x in values], rng,
                              10000 if name == "overall" else 2000)
                for name, values in sorted(grouped.items())}
    report = {"status": "complete", "split": args.split, "seed": 20261115,
              "summary_sha256": hashlib.sha256(summary_file.read_bytes()).hexdigest(),
              "comparisons": results,
              "limitations": ["Scores are automatic proxies and do not establish explanation quality.",
                              "Intervals resample examples, not independent training runs; only one model seed was used.",
                              "Many paired comparisons and groups are exploratory; p-values are not adjusted for multiplicity.",
                              "Group dependencies, source ambiguity, pretraining exposure, and prior reference review remain possible."]}
    dest = OUTPUT / f"paired_{args.split}_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("PAIRED_SUMMARY_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
