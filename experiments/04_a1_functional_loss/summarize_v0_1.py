#!/usr/bin/env python3
"""Summarize matched A1 development results and paired prediction differences."""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/training/a1_pilot_v0_1.json"
ADDENDUM = ROOT / "configs/training/a1_pilot_addendum_v0_1.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path, key):
    with path.open(encoding="utf8") as handle:
        rows = [json.loads(line) for line in handle]
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}: {path}")
    return result


def paired_differences(candidate, baseline, operation, kind):
    ids = set(candidate) & set(baseline)
    if ids != set(candidate) or ids != set(baseline):
        raise ValueError("Prediction sample IDs differ between methods")
    result = collections.Counter()
    for ident in ids:
        a, b = candidate[ident], baseline[ident]
        if a["operation"] != b["operation"]:
            raise ValueError("Operation mismatch")
        if operation != "overall" and a["operation"] != operation:
            continue
        if kind == "pairs":
            success = lambda row: all(x["answer_correct"] for x in row["assessments"])
        else:
            success = lambda row: bool(row["proxy"].get("proxy_success"))
        ca, cb = success(a), success(b)
        result["n"] += 1
        result["candidate_success"] += int(ca)
        result["baseline_success"] += int(cb)
        result["candidate_only"] += int(ca and not cb)
        result["baseline_only"] += int(cb and not ca)
        result["both_success"] += int(ca and cb)
    out = {key: result[key] for key in ("n", "candidate_success", "baseline_success", "candidate_only", "baseline_only", "both_success")}
    out["paired_difference_percentage_points"] = (
        100 * (result["candidate_success"] - result["baseline_success"]) / result["n"] if result["n"] else None)
    return out


def main():
    cfg = read(CONFIG)
    output = ROOT / cfg["output_dir"]
    dest = output / "summary_candidate_validation_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    methods = ("F0", "A1", "F1", "A1T", "F1T", "A1G", "BASE", "BASE_SKILL")
    metrics, pairs, probe, runs = {}, {}, {}, {}
    for method in methods:
        directory = output / "evaluation" / method
        metrics[method] = read(directory / "metrics.json")
        if metrics[method].get("status") != "complete":
            raise ValueError(f"Evaluation incomplete for {method}")
        pairs[method] = records(directory / "paired_predictions.jsonl", "pair_id")
        probe[method] = records(directory / "project_dev_probe_predictions.jsonl", "sample_id")
        path = output / "adapters" / method / "result.json"
        if path.exists():
            runs[method] = read(path)
            if runs[method].get("status") != "complete":
                raise ValueError(f"Training incomplete for {method}")
    comparisons = {}
    for candidate in ("A1", "A1T", "A1G"):
        baselines = ("F0", "F1", "BASE", "BASE_SKILL") if candidate == "A1" else ("F0", "F1T", "A1T", "BASE", "BASE_SKILL")
        for baseline in baselines:
            if candidate == baseline:
                continue
            key = candidate + "_vs_" + baseline
            comparisons[key] = {kind: {op: paired_differences(source[candidate], source[baseline], op, kind)
                                      for op in ("overall", *cfg["operations"])}
                                for kind, source in (("pairs", pairs), ("project_dev_probe", probe))}
    method_summary = {}
    for method in methods:
        value = metrics[method]
        training = runs.get(method)
        method_summary[method] = {
            "pair_groups": value["pair_groups"], "project_dev_probe": value["project_dev_probe"],
            "model_generations": value["model_generations"], "skill_retry_count": value["skill_retry_count"],
            "free_generation_input_tokens": value["free_generation_input_tokens"],
            "free_generation_output_tokens": value["free_generation_output_tokens"],
            "eval_seconds_including_candidate_scoring": value["seconds_including_candidate_scoring"],
            "training_seconds": training.get("training_seconds_excluding_model_load_and_save") if training else None,
            "training_forward_input_tokens": training.get("forward_input_tokens_including_repetition") if training else None,
            "peak_training_gpu_gib": training.get("max_allocated_gpu_gib") if training else None}
    result = {"status": "complete", "experiment_id": cfg["experiment_id"], "split": "candidate_validation",
        "methods": method_summary, "matched_prediction_comparisons": comparisons,
        "limitations": cfg["limitations"] + read(ADDENDUM)["limitations"] + [
            "One training seed; method decisions have already inspected the development set. No statistical claims or final test claims.",
            "Only 16 pairs per operation; no uncertainty estimate or statement of no harm.",
            "Judge/Produce/Choose paired tasks are highly templated; Change uses simple code and exact marker replacement.",
            "Evidence mention and source reference scores are proxies, not semantic or independent human review.",
            "Prompt/Skill versus adapters use different training and inference resources; cost fields must accompany comparisons."]}
    with dest.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("A1_SUMMARY_COMPLETE", str(dest), flush=True)


if __name__ == "__main__":
    main()
