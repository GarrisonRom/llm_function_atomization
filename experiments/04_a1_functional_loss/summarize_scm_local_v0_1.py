#!/usr/bin/env python3
"""Summarize the controlled SCM interventions without using final test data."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/training/a1_scm_local_intervention_v0_1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": statistics.fmean(values),
            "p10": percentile(values, 0.1), "median": statistics.median(values),
            "p90": percentile(values, 0.9), "min": min(values), "max": max(values)}


def paired_effect(values, seed, repeats):
    values = list(values)
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Missing or non-finite paired differences")
    answer = {"n": len(values), "mean": statistics.fmean(values),
              "median": statistics.median(values),
              "positive": sum(value > 1e-12 for value in values),
              "negative": sum(value < -1e-12 for value in values),
              "approximately_zero": sum(abs(value) <= 1e-12 for value in values)}
    if len(values) >= 10:
        rng = random.Random(seed)
        draws = [statistics.fmean(values[rng.randrange(len(values))] for _ in values)
                 for _ in range(repeats)]
        answer["paired_case_bootstrap_95_percentile"] = [percentile(draws, 0.025), percentile(draws, 0.975)]
    return answer


def metric(record, method, name):
    branch = record["branches"][method]
    if name == "probe_reference_nll":
        return branch["probe_after"]["mean_reference_token_nll"]
    if name == "probe_joint_margin":
        return branch["probe_after"]["joint_delta"]
    if name == "probe_weaker_margin":
        return min(branch["probe_after"]["margins"])
    if name == "probe_both_rankings_correct":
        return float(branch["probe_after"]["both_candidate_rankings_correct"])
    if name == "train_initial_weaker_margin":
        weaker_side = min(range(2), key=lambda index: record["train_before"]["margins"][index])
        return branch["train_after"]["margins"][weaker_side]
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("micro", "main"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    root = ROOT / cfg["output_dir"]
    destination = root / args.mode
    result_path = destination / "result.json"
    record_path = destination / "interventions.jsonl"
    selection_path = root / "selection.json"
    result = json.loads(result_path.read_text(encoding="utf8"))
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    if (result["status"] != "complete" or result["mode"] != args.mode
            or result["config_sha256"] != sha(CONFIG)
            or result["selection_sha256"] != sha(selection_path)
            or result["intervention_records_sha256"] != sha(record_path)):
        raise ValueError("Result or frozen-input provenance mismatch")
    with record_path.open(encoding="utf8") as stream:
        records = [json.loads(line) for line in stream]
    expected_per_op = cfg["micro_pairs_per_operation"] if args.mode == "micro" else cfg["pairs_per_operation"]
    counts = collections.Counter(row["operation"] for row in records)
    if len(records) != result["pairs"] or counts != {op: expected_per_op for op in cfg["operations"]}:
        raise ValueError("Unexpected record counts")
    train_groups, probe_groups = set(), set()
    for row in records:
        item = row["selection"]
        if item not in selection["items"][row["operation"]][:expected_per_op]:
            raise ValueError("Record is absent from the frozen selection")
        if item["train_source_component"] in train_groups or item["probe_source_component"] in probe_groups:
            raise ValueError("Repeated known source component")
        train_groups.add(item["train_source_component"])
        probe_groups.add(item["probe_source_component"])
        if set(row["branches"]) != set(cfg["branches"]):
            raise ValueError("Incomplete branch outputs")

    metrics = ("probe_reference_nll", "probe_joint_margin", "probe_weaker_margin",
               "probe_both_rankings_correct", "train_initial_weaker_margin")
    comparisons = (("A1", "F0"), ("F1", "F0"), ("A1T", "F0"), ("F1", "A1"), ("A1T", "A1"))
    output = {}
    for operation in cfg["operations"]:
        rows = [row for row in records if row["operation"] == operation]
        masked = [row for row in rows if row["train_before"]["relative_candidate_match_q"] > 0.99
                  and not row["train_before"]["both_candidate_rankings_correct"]]
        entry = {"pairs": len(rows), "train_language": dict(collections.Counter(row["train_language"] for row in rows)),
                 "probe_language": dict(collections.Counter(row["probe_language"] for row in rows)),
                 "train_variant": dict(collections.Counter(row["train_variant"] for row in rows)),
                 "probe_variant": dict(collections.Counter(row["probe_variant"] for row in rows)),
                 "joint_q_over_0_99": sum(row["train_before"]["relative_candidate_match_q"] > 0.99 for row in rows),
                 "joint_q_over_0_99_but_one_side_wrong": len(masked),
                 "sft_gradient_norm": distribution(row["gradient_diagnostic"]["sft_gradient_norm"] for row in rows),
                 "auxiliary_gradients": {}, "updates": {}, "paired_effects": {}, "masked_training_pairs": {}}
        for method in ("A1", "F1", "A1T"):
            aux = [row["gradient_diagnostic"]["auxiliary"][method] for row in rows]
            entry["auxiliary_gradients"][method] = {
                "weighted_aux_to_sft_norm": distribution(item["weighted_aux_to_sft_ratio"] for item in aux),
                "cosine_with_sft": distribution(item["cosine_with_sft"] for item in aux),
                "ratio_below_0_01": sum(item["weighted_aux_to_sft_ratio"] is not None
                                         and item["weighted_aux_to_sft_ratio"] < 0.01 for item in aux)}
        for method in cfg["branches"]:
            updates = [row["branches"][method]["update"] for row in rows]
            entry["updates"][method] = {
                "gradient_norm_before_clip": distribution(item["gradient_norm_before_clip"] for item in updates),
                "actual_parameter_delta_norm": distribution(item["actual_parameter_delta_norm"] for item in updates),
                "clipped": sum(item["clip_scale"] < 1.0 for item in updates)}
        for first, second in comparisons:
            key = f"{first}_minus_{second}"
            entry["paired_effects"][key] = {}
            for name in metrics:
                seed_material = f"{cfg['selection_seed']}|{operation}|{key}|{name}".encode()
                seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
                diffs = [metric(row, first, name) - metric(row, second, name) for row in rows]
                entry["paired_effects"][key][name] = paired_effect(diffs, seed, cfg["bootstrap_replicates"])
            if masked and key == "F1_minus_A1":
                diffs = [metric(row, first, "train_initial_weaker_margin")
                         - metric(row, second, "train_initial_weaker_margin") for row in masked]
                entry["masked_training_pairs"][key + "_initial_weaker_margin"] = paired_effect(
                    diffs, cfg["selection_seed"], cfg["bootstrap_replicates"])
        output[operation] = entry

    examples = [{"operation": row["operation"], "selection": row["selection"],
                 "probe_views": row["probe_views"], "no_update_generated": row["no_update_generated"],
                 "branches": {method: row["branches"][method].get("generated") for method in cfg["branches"]}}
                for row in records if row["probe_views"] is not None]
    summary = {"status": "complete", "mode": args.mode, "pairs": len(records),
               "result_sha256": sha(result_path), "records_sha256": sha(record_path),
               "selection_sha256": sha(selection_path), "summary_script_sha256": sha(Path(__file__)),
               "paired_bootstrap_replicates": cfg["bootstrap_replicates"],
               "paired_bootstrap_unit": "one unique selected training/probe source-component pair, within operation",
               "metric_directions": {"probe_reference_nll": "lower is better",
                                     "probe_joint_margin": "higher, but may hide a wrong side",
                                     "probe_weaker_margin": "higher ranks the less-preferred side better",
                                     "probe_both_rankings_correct": "higher",
                                     "train_initial_weaker_margin": "higher on the initially weaker training side"},
               "operations": output, "limitations": result["limitations"] + [
                   "Intervals resample these selected cases at one checkpoint; they are not variation across training seeds or a population of unseen templates.",
                   "Candidate log-score comparisons are not free-generation accuracy, and automated example assessments are proxies.",
                   "Stratification by a pre-update diagnostic is exploratory; it does not identify a mediated causal effect."]}
    for name, payload in (("summary.json", summary), ("generation_examples.json", examples)):
        with (destination / name).open("x", encoding="utf8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print("A1_SCM_SUMMARY_COMPLETE", json.dumps({"mode": args.mode, "pairs": len(records),
                                                   "generation_pairs": len(examples)}), flush=True)


if __name__ == "__main__":
    main()
