#!/usr/bin/env python3
"""Summarize larger-run predictions and sample-matched v0.1 contrasts."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import summarize_paired_v0_1 as paired

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/experiments/scale_four_operations_v0_1"
NEW = ROOT / "outputs/experiments/scale_four_operations_v0_2"
PROTOCOL = ROOT / "experiments/03_scale_up/larger_scale_protocol_v0_3.json"
METHODS = ("sft", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl")
CONDITIONS = ("sft", "sft_skill", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    data = NEW / ("data" if args.split == "candidate_validation" else "final_data")
    old_data = OLD / ("data" if args.split == "candidate_validation" else "final_data")
    root = NEW if args.split == "candidate_validation" else NEW / "final_results"
    old_root = OLD if args.split == "candidate_validation" else OLD / "final_results"
    data_manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    train_manifest = json.loads((NEW / "data/manifest.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(20261115)
    summaries, resources, contrasts = {}, {}, {}
    for op in paired.OPS:
        name = f"{op}_{args.split}.jsonl"
        source = data / name
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != data_manifest["files"][name]["sha256"] or digest != hashlib.sha256((old_data / name).read_bytes()).hexdigest():
            raise ValueError(f"Validation/test views are not identical: {op}")
        rows = [json.loads(line) for line in source.open(encoding="utf8")]
        ids = [row["sample_id"] for row in rows]
        conditions = list(CONDITIONS)
        if args.split == "final_test":
            if data_manifest["protocol_sha256"] != hashlib.sha256(PROTOCOL.read_bytes()).hexdigest():
                raise ValueError("Protocol mismatch")
            conditions = data_manifest["conditions_by_operation"][op]
        elif (NEW / "adapters" / op / "ai_rl/result.json").exists():
            conditions.append("ai_rl")
        elif not (NEW / f"local_ai_reward_{op}/rl_gate.json").exists():
            raise ValueError(f"Missing AI reward gate outcome: {op}")
        predictions = {}; summaries[op] = {}
        for name in ("base", "base_skill", *conditions):
            folder = (old_root if name in ("base", "base_skill") else root) / "evaluation" / op / name
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
            predictions[name] = [json.loads(line) for line in (folder / "predictions.jsonl").open(encoding="utf8")]
            if [row["sample_id"] for row in predictions[name]] != ids or metrics["split"] != args.split:
                raise ValueError(f"Mismatched IDs or split: {op}/{name}")
            successes = sum(bool(row["score"]["proxy_success"]) for row in predictions[name])
            if successes != metrics["groups"]["overall"]["proxy_success"]:
                raise ValueError(f"Metric mismatch: {op}/{name}")
            summaries[op][name] = {"n": len(ids), "proxy_success": successes,
                "format_valid": metrics["groups"]["overall"]["format_valid"],
                "model_generations": metrics["model_generations"], "input_tokens": metrics["input_tokens"],
                "output_tokens": metrics["output_tokens"], "groups": metrics["groups"]}
        old_sft = old_root / "evaluation" / op / "sft/predictions.jsonl"
        predictions["smaller_sft"] = [json.loads(line) for line in old_sft.open(encoding="utf8")]
        if [row["sample_id"] for row in predictions["smaller_sft"]] != ids:
            raise ValueError(f"Smaller SFT IDs differ: {op}")
        contrast_pairs = [("sft", "smaller_sft"), ("sft", "base"), ("sft_skill", "sft"),
                          ("pair_dpo", "pair_sft"), ("nlft_auto", "nlft_matched_sft"),
                          ("rule_rl", "rule_rl_sft")]
        if "ai_rl" in predictions:
            contrast_pairs.append(("ai_rl", "rule_rl_sft"))
        contrasts[op] = {}
        for a, b in contrast_pairs:
            groups = collections.defaultdict(list)
            for x, y in zip(predictions[a], predictions[b], strict=True):
                outcome = (bool(x["score"]["proxy_success"]), bool(y["score"]["proxy_success"]))
                groups["overall"].append(outcome); groups["stratum/" + x["stratum"]].append(outcome)
                groups["language/" + x["language"]].append(outcome)
            contrasts[op][a + "_minus_" + b] = {key: paired.compare(
                [v[0] for v in values], [v[1] for v in values], rng, 10000 if key == "overall" else 2000)
                for key, values in sorted(groups.items())}
        resources[op] = {}
        for method in (*METHODS, *(("ai_rl",) if "ai_rl" in predictions else ())):
            result = json.loads((NEW / "adapters" / op / method / "result.json").read_text(encoding="utf8"))
            if result["status"] != "complete":
                raise ValueError(f"Incomplete model: {op}/{method}")
            resources[op][method] = result
        for a, b, key in (("pair_sft", "pair_dpo", "pair_data_sha256"),
                          ("nlft_auto", "nlft_matched_sft", "feedback_data_sha256"),
                          ("rule_rl", "rule_rl_sft", "ordered_sample_ids_sha256")):
            if resources[op][a][key] != resources[op][b][key] or resources[op][a]["optimizer_steps"] != resources[op][b]["optimizer_steps"]:
                raise ValueError(f"Matched comparison mismatch: {op}/{a}/{b}")
        if "ai_rl" in resources[op] and (resources[op]["ai_rl"]["ordered_sample_ids_sha256"] != resources[op]["rule_rl_sft"]["ordered_sample_ids_sha256"]
                or resources[op]["ai_rl"]["optimizer_steps"] != resources[op]["rule_rl_sft"]["optimizer_steps"]):
            raise ValueError(f"AI reward comparison mismatch: {op}")
    result = {"status": "complete", "split": args.split, "summary": summaries, "contrasts": contrasts,
              "training": resources, "data_manifest_sha256": hashlib.sha256((NEW / "data/manifest.json").read_bytes()).hexdigest(),
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "training_counts": {op: train_manifest["files"][f"{op}_candidate_train.jsonl"]["rows"] for op in paired.OPS},
              "limitations": ["Reference labels, reasoning and AI feedback await independent human review.",
                              "Intervals resample examples rather than independently trained models; one seed and multiple comparisons.",
                              "Source and synthetic task distributions differ; some languages and quotas are small.",
                              "Project test references had prior assistant access; public pretraining contamination is unmeasured."]}
    dest = NEW / f"summary_{args.split}_v0_2.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("LARGER_SUMMARY_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
