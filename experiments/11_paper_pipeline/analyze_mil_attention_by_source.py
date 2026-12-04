#!/usr/bin/env python3
"""Describe saved MIL span-attention mass by source and answer weak label."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from report_answer_classifier_metrics import CLASSES, digest

ROOT = Path(__file__).resolve().parents[2]


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def unique_map(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate answer id")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mil-directory", required=True)
    ap.add_argument("--baseline-directory", required=True)
    ap.add_argument("--structure-directory", required=True)
    ap.add_argument("--private-selection", required=True)
    ap.add_argument("--output-directory", required=True)
    ap.add_argument("--partition", default="gradient_confirmation")
    args = ap.parse_args()
    mil, baseline, structure, private = (ROOT / args.mil_directory, ROOT / args.baseline_directory,
                                         ROOT / args.structure_directory, ROOT / args.private_selection)
    mm = json.loads((mil / "manifest.json").read_text(encoding="utf-8"))
    bm = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads((structure / "clusters/summary.json").read_text(encoding="utf-8"))
    checkpoint = mil / "span_mil_best.pt"
    if (mm.get("status") != "complete" or bm.get("status") != "complete" or
            frozen.get("status") != "anonymous_structure_frozen" or frozen["selected_k"] != 16 or
            digest(mil / "predictions.jsonl") != mm["predictions_sha256"] or
            digest(baseline / "predictions.jsonl") != bm["predictions_sha256"] or
            digest(private) != mm["private_selection_sha256"] or
            digest(private) != bm["private_selection_sha256"] or
            digest(structure / "clusters/summary.json") != mm["structure_summary_sha256"] or
            digest(structure / "clusters/assignment_digests.jsonl") != frozen["assignment_digests_sha256"]):
        raise ValueError("input manifests do not match")
    assignments = unique_map(lines(structure / "clusters/assignment_digests.jsonl"), "anonymous_answer_id")
    priors = unique_map(lines(baseline / "predictions.jsonl"), "aid")
    labels = unique_map(lines(private), "anonymous_answer_id")
    predictions = [x for x in lines(mil / "predictions.jsonl") if x["partition"] == args.partition]
    if not predictions or len({x["aid"] for x in predictions}) != len(predictions):
        raise ValueError("no predictions or duplicate ids")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    bias = state["bias"].detach().cpu().numpy().astype(np.float64)
    if bias.shape != (4,) or not np.isfinite(bias).all():
        raise ValueError("invalid classifier bias")
    records, group = [], defaultdict(list)
    max_probability_error = 0.0
    for row in predictions:
        aid = row["aid"]
        label, prior = labels.get(aid), priors.get(aid)
        if (not label or not prior or label["partition"] != args.partition or prior["partition"] != args.partition or
                label["operation"] != row["operation"] or prior["operation"] != row["operation"] or
                row["operation"] not in CLASSES or aid not in assignments):
            raise ValueError("answer metadata mismatch")
        h = np.asarray(prior["histogram"], dtype=np.float64)
        assign_path = structure / "clusters/anonymous_assignments" / (aid + ".npz")
        attention_path = mil / "span_attention" / (aid + ".npz")
        if h.shape != (16,) or not np.isfinite(h).all() or digest(assign_path) != assignments[aid]["sha256"]:
            raise ValueError("invalid histogram or changed cluster assignment")
        with np.load(attention_path, allow_pickle=False) as a, np.load(assign_path, allow_pickle=False) as s:
            index = a["valid_candidate_indices"].astype(np.int64)
            alpha = a["class_attention"].astype(np.float64)
            values = a["class_values"].astype(np.float64)
            all_q = s["cluster_id"].astype(np.int64)
            if (alpha.ndim != 2 or alpha.shape[1] != 4 or alpha.shape != values.shape or len(index) != len(alpha) or
                    np.any(index < 0) or np.any(index >= len(all_q)) or len(np.unique(index)) != len(index) or
                    not np.isfinite(alpha).all() or not np.isfinite(values).all() or np.any(alpha < 0) or
                    not np.allclose(alpha.sum(axis=0), 1.0, atol=1e-5, rtol=0)):
                raise ValueError("invalid attention artifact")
            q = all_q[index]
            if np.any((q < 0) | (q >= 16)):
                raise ValueError("invalid cluster id")
            mass, components = np.zeros((16, 4)), np.zeros((16, 4))
            np.add.at(mass, q, alpha)
            np.add.at(components, q, alpha * values)
        logits = bias + components.sum(axis=0)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        stored = np.asarray(row["probabilities"]["span_mil"], dtype=np.float64)
        error = float(np.max(np.abs(p - stored)))
        if not np.isfinite(error) or error > 2e-6:
            raise ValueError("saved attention does not reconstruct prediction")
        max_probability_error = max(max_probability_error, error)
        source = str(label.get("source_dataset", ""))
        rec = {"aid": aid, "source_dataset": source, "operation": row["operation"],
               "material_group_id": label["material_group_id"], "histogram_prior": h.tolist(),
               "attention_mass_by_cluster_class": mass.tolist(), "logit_component_by_cluster_class": components.tolist(),
               "attention_sha256": digest(attention_path)}
        records.append(rec)
        group[(source, row["operation"])].append(rec)
    aggregates = []
    for (source, operation), block in sorted(group.items()):
        aggregates.append({"source_dataset": source, "operation": operation, "answers": len(block),
            "material_groups": len({x["material_group_id"] for x in block}),
            "mean_histogram_prior": np.mean([x["histogram_prior"] for x in block], axis=0).tolist(),
            "mean_attention_mass_by_cluster_class": np.mean([x["attention_mass_by_cluster_class"] for x in block], axis=0).tolist(),
            "mean_logit_component_by_cluster_class": np.mean([x["logit_component_by_cluster_class"] for x in block], axis=0).tolist()})
    out = ROOT / args.output_directory
    out.mkdir(parents=True, exist_ok=False)
    with (out / "per_answer.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {"status": "complete", "partition": args.partition, "answers": len(records),
              "classes": list(CLASSES), "clusters": 16, "by_source_and_weak_label": aggregates,
              "max_reconstructed_probability_error": max_probability_error,
              "per_answer_sha256": digest(out / "per_answer.jsonl"), "checkpoint_sha256": digest(checkpoint),
              "mil_manifest_sha256": digest(mil / "manifest.json"), "baseline_manifest_sha256": digest(baseline / "manifest.json"),
              "script_sha256": digest(Path(__file__)), "private_selection_sha256": digest(private),
              "limitations": ["Descriptive post-hoc analysis of the previously examined confirmation split.",
                "Attention weights are model pooling coefficients, not causal importance or span ground truth.",
                "Sources, task families, language and templates may be confounded.",
                "Mean is over answers, and overlapping spans are not independent observations."]}
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "answers": len(records), "groups": len(aggregates),
                      "max_probability_error": max_probability_error, "output": str(out)}), flush=True)


if __name__ == "__main__":
    main()
