#!/usr/bin/env python3
"""Summarize the deduplicated original plus expanded FP32 interventions."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from summarize_scm_local_v0_1 import distribution, metric, paired_effect, sha

CONFIG = ROOT / "configs/training/a1_scm_expansion_v0_1.json"


def main():
    argparse.ArgumentParser().parse_args()
    expansion = json.loads(CONFIG.read_text(encoding="utf8"))
    v2 = json.loads((ROOT / expansion["parent_precision_config"]).read_text(encoding="utf8"))
    parent = json.loads((ROOT / expansion["parent_local_config"]).read_text(encoding="utf8"))
    selection_path = ROOT / expansion["output_dir"] / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    out = ROOT / expansion["output_dir"] / "combined"
    result_path, records_path = out / "result.json", out / "interventions.jsonl"
    result = json.loads(result_path.read_text(encoding="utf8"))
    if (result["status"] != "complete" or result["mode"] != "combined" or result["config_sha256"] != sha(CONFIG)
            or result["selection_sha256"] != sha(selection_path) or result["intervention_records_sha256"] != sha(records_path)):
        raise ValueError("Result or frozen-input provenance mismatch")
    with records_path.open(encoding="utf8") as stream:
        records = [json.loads(line) for line in stream]
    expected = expansion["target_pairs_per_operation"]
    counts = collections.Counter(row["operation"] for row in records)
    if len(records) != result["pairs"] or counts != {op: expected for op in parent["operations"]}:
        raise ValueError("Unexpected number of records")
    train_groups, probe_groups = set(), set()
    for row in records:
        item = row["selection"]
        if item not in selection["items"][row["operation"]][:expected]:
            raise ValueError("Record not in frozen selection")
        if item["train_source_component"] in train_groups or item["probe_source_component"] in probe_groups:
            raise ValueError("Repeated known source component")
        train_groups.add(item["train_source_component"])
        probe_groups.add(item["probe_source_component"])
        if set(row["branches"]) != set(v2["branches"]):
            raise ValueError("Unexpected branch set")

    comparisons = (("A1", "F0"), ("F1", "F0"), ("A1T", "F0"), ("F1", "A1"), ("A1T", "A1"),
                   ("F1N", "F0"), ("A1TN", "F0"), ("A1TN", "F1N"))
    metrics = ("probe_reference_nll", "probe_joint_margin", "probe_weaker_margin",
               "probe_both_rankings_correct", "train_initial_weaker_margin")
    operations = {}
    for operation in parent["operations"]:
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
        for method in v2["branches"]:
            usable = [row["branches"][method]["update"] for row in rows
                      if row["branches"][method]["status"] == "complete"]
            entry["updates"][method] = {"available": len(usable), "unavailable": len(rows)-len(usable),
                "gradient_norm_before_clip": distribution(item["gradient_norm_before_clip"] for item in usable),
                "actual_parameter_delta_norm": distribution(item["actual_parameter_delta_norm"] for item in usable),
                "clipped": sum(item["clip_scale"] < 1.0 for item in usable)}
        for first, second in comparisons:
            key = f"{first}_minus_{second}"
            usable = [row for row in rows if row["branches"][first]["status"] == "complete"
                      and row["branches"][second]["status"] == "complete"]
            entry["paired_effects"][key] = {}
            for name in metrics:
                seed_text = f"{parent['selection_seed']}|v2|{operation}|{key}|{name}".encode()
                seed = int(hashlib.sha256(seed_text).hexdigest()[:16], 16)
                diffs = [metric(row, first, name) - metric(row, second, name) for row in usable]
                entry["paired_effects"][key][name] = paired_effect(diffs, seed, parent["bootstrap_replicates"]) if diffs else {"n": 0}
            if masked and key == "F1_minus_A1":
                diffs = [metric(row, first, "train_initial_weaker_margin")
                         - metric(row, second, "train_initial_weaker_margin") for row in masked]
                entry["masked_training_pairs"][key + "_initial_weaker_margin"] = paired_effect(
                    diffs, parent["selection_seed"], parent["bootstrap_replicates"])
        operations[operation] = entry
    examples = [{"operation": row["operation"], "selection": row["selection"], "probe_views": row["probe_views"],
                 "no_update_generated": row["no_update_generated"],
                 "branches": {method: row["branches"][method].get("generated") for method in v2["branches"]}}
                for row in records if row["probe_views"] is not None]
    summary = {"status": "complete", "mode": "combined", "pairs": len(records), "config_sha256": sha(CONFIG),
        "result_sha256": sha(result_path), "records_sha256": sha(records_path), "selection_sha256": sha(selection_path),
        "summary_script_sha256": sha(Path(__file__)), "summary_helper_sha256": sha(Path(__file__).parent / "summarize_scm_local_v0_1.py"),
        "paired_bootstrap_replicates": parent["bootstrap_replicates"],
        "paired_bootstrap_unit": "one selected training/probe source-component pair within operation",
        "metric_directions": {"probe_reference_nll": "lower is better",
            "probe_joint_margin": "higher but may hide a wrong side", "probe_weaker_margin": "higher",
            "probe_both_rankings_correct": "higher", "train_initial_weaker_margin": "higher"},
        "operations": operations, "limitations": result["limitations"]}
    for name, payload in (("summary.json", summary), ("generation_examples.json", examples)):
        with (out / name).open("x", encoding="utf8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print("A1_SCM_EXPANSION_SUMMARY_COMPLETE", json.dumps({"mode": "combined", "pairs": len(records),
                                                             "generation_pairs": len(examples)}), flush=True)


if __name__ == "__main__":
    main()
