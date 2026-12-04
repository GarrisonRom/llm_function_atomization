#!/usr/bin/env python3
"""Summarize same-start continuations on identical validation cases."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

import summarize_paired_v0_1 as paired
import train_continued_dpo_v0_1 as training


def read_predictions(folder, expected_ids):
    metrics_path = folder / "metrics.json"
    predictions_path = folder / "predictions.jsonl"
    metrics = json.loads(metrics_path.read_text(encoding="utf8"))
    rows = [json.loads(line) for line in predictions_path.open(encoding="utf8")]
    if (metrics.get("status") != "complete" or metrics.get("split") != "candidate_validation" or
            [row["sample_id"] for row in rows] != expected_ids or metrics.get("n") != len(rows) or
            sum(bool(row["score"]["proxy_success"]) for row in rows) != metrics["groups"]["overall"]["proxy_success"]):
        raise ValueError(f"Validation predictions or recorded metric mismatch: {folder}")
    return rows, {"metrics_sha256": training.common.digest(metrics_path),
                  "predictions_sha256": training.common.digest(predictions_path),
                  "n": metrics["n"], "model_generations": metrics["model_generations"],
                  "input_tokens": metrics["input_tokens"], "output_tokens": metrics["output_tokens"],
                  "wall_seconds_batched": metrics["wall_seconds_batched"], "groups": metrics["groups"]}


def main():
    dest = training.OUTPUT / "summary_candidate_validation_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    rng = np.random.default_rng(20261115)
    all_results = {}
    for op in training.OPS:
        data = training.LARGER / "data" / f"{op}_candidate_validation.jsonl"
        manifest = json.loads((training.LARGER / "data/manifest.json").read_text(encoding="utf8"))
        if training.common.digest(data) != manifest["files"][data.name]["sha256"]:
            raise ValueError(f"Validation hash mismatch: {op}")
        ids = [json.loads(line)["sample_id"] for line in data.open(encoding="utf8")]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate validation IDs: {op}")
        folders = {"starting_sft": training.LARGER / "evaluation" / op / "sft"}
        folders.update({method: training.OUTPUT / "evaluation" / op / method for method in training.METHODS})
        predictions, metrics = {}, {}
        for name, folder in folders.items():
            predictions[name], metrics[name] = read_predictions(folder, ids)
        results = {method: json.loads((training.OUTPUT / "adapters" / op / method / "result.json").read_text(encoding="utf8"))
                   for method in training.METHODS}
        sft, dpo = (results[name] for name in training.METHODS)
        keys = ("starting_sft_result_sha256", "starting_adapter_sha256", "pair_data_sha256", "ordered_sample_ids_sha256",
                "optimizer_steps", "example_exposures", "seed", "learning_rate")
        if any(sft.get(key) != dpo.get(key) for key in keys):
            raise ValueError(f"Continued SFT/DPO matching failed: {op}")
        comparisons = {}
        for a, b in (("continued_pair_dpo", "continued_pair_sft"),
                     ("continued_pair_dpo", "starting_sft"), ("continued_pair_sft", "starting_sft")):
            groups = collections.defaultdict(list)
            for x, y in zip(predictions[a], predictions[b], strict=True):
                outcome = (bool(x["score"]["proxy_success"]), bool(y["score"]["proxy_success"]))
                groups["overall"].append(outcome)
                groups["stratum/" + x["stratum"]].append(outcome)
                groups["language/" + x["language"]].append(outcome)
            comparisons[f"{a}_minus_{b}"] = {key: paired.compare(
                [x[0] for x in values], [x[1] for x in values], rng, 10000 if key == "overall" else 2000)
                for key, values in sorted(groups.items())}
        all_results[op] = {"metrics": metrics, "training": results, "paired_comparisons": comparisons}
    report = {"status": "complete", "split": "candidate_validation",
              "protocol_sha256": training.common.digest(training.PROTOCOL),
              "operations": all_results,
              "limitations": ["Post-hoc development comparison, not a blinded final test.",
                              "Automatic proxy labels and rationale checks do not replace human review.",
                              "One seed and multiple exploratory comparisons; intervals resample cases, not trained models.",
                              "Same-start SFT/DPO use different information and compute; training pairs overlap the initial SFT view."]}
    with dest.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("CONTINUED_PAIR_SUMMARY_COMPLETE", str(dest), flush=True)


if __name__ == "__main__":
    main()
