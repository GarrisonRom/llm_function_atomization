#!/usr/bin/env python3
"""Paired material-group bootstrap of answer-classifier performance differences."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from report_answer_classifier_metrics import CLASSES, digest, scores_from_confusion

ROOT = Path(__file__).resolve().parents[2]


def load(run, feature, private_hash, partition):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    predictions = run / "predictions.jsonl"
    if (manifest.get("status") != "complete" or digest(predictions) != manifest["predictions_sha256"] or
            manifest["private_selection_sha256"] != private_hash):
        raise ValueError("run provenance does not match")
    result = {}
    with predictions.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["partition"] != partition:
                continue
            p = row["probabilities"].get(feature)
            if p is None:
                continue
            a = np.asarray(p, dtype=np.float64)
            if (row["aid"] in result or row["operation"] not in CLASSES or a.shape != (4,) or
                    not np.isfinite(a).all() or np.any(a < 0) or not np.isclose(a.sum(), 1.0)):
                raise ValueError("duplicate or invalid prediction")
            result[row["aid"]] = {"operation": row["operation"], "guess": int(np.argmax(a))}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a-run", required=True)
    p.add_argument("--a-feature", required=True)
    p.add_argument("--b-run", required=True)
    p.add_argument("--b-feature", required=True)
    p.add_argument("--private-selection", required=True)
    p.add_argument("--output-directory", required=True)
    p.add_argument("--partition", default="gradient_confirmation")
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--iterations", type=int, default=2000)
    args = p.parse_args()
    private = ROOT / args.private_selection
    private_hash = digest(private)
    with private.open(encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    by_id = {r["anonymous_answer_id"]: r for r in rows}
    if len(by_id) != len(rows) or args.iterations < 1:
        raise ValueError("duplicate private ids or invalid iteration count")
    a = load(ROOT / args.a_run, args.a_feature, private_hash, args.partition)
    b = load(ROOT / args.b_run, args.b_feature, private_hash, args.partition)
    if set(a) != set(b) or not a:
        raise ValueError("models do not have the same prediction ids")
    per_group = defaultdict(lambda: np.zeros((2, 4, 4), dtype=np.int64))
    for aid in sorted(a):
        row = by_id.get(aid)
        if (not row or row["partition"] != args.partition or a[aid]["operation"] != row["operation"] or
                b[aid]["operation"] != row["operation"]):
            raise ValueError("label or partition mismatch")
        truth = CLASSES.index(row["operation"])
        per_group[row["material_group_id"]][0, truth, a[aid]["guess"]] += 1
        per_group[row["material_group_id"]][1, truth, b[aid]["guess"]] += 1
    arrays = np.stack([per_group[g] for g in sorted(per_group)])
    observed = arrays.sum(axis=0)
    sa, sb = scores_from_confusion(observed[0]), scores_from_confusion(observed[1])
    result_values = {"accuracy": sa["accuracy"] - sb["accuracy"],
                     "macro_f1": sa["macro"]["f1"] - sb["macro"]["f1"]}
    rng = np.random.Generator(np.random.PCG64(args.seed))
    replicates = {"accuracy": [], "macro_f1": []}
    for _ in range(args.iterations):
        ix = rng.integers(0, len(arrays), size=len(arrays))
        m = arrays[ix].sum(axis=0)
        x, y = scores_from_confusion(m[0]), scores_from_confusion(m[1])
        replicates["accuracy"].append(x["accuracy"] - y["accuracy"])
        if x["macro"]["classes_with_support"] == 4 and y["macro"]["classes_with_support"] == 4:
            replicates["macro_f1"].append(x["macro"]["f1"] - y["macro"]["f1"])
    intervals = {k: {"lower": float(np.quantile(v, .025)) if v else None,
                     "upper": float(np.quantile(v, .975)) if v else None, "valid_replicates": len(v)}
                 for k, v in replicates.items()}
    out = ROOT / args.output_directory
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "complete", "a": args.a_feature, "b": args.b_feature,
              "partition": args.partition, "paired_answers": len(a), "material_groups": len(arrays),
              "difference_a_minus_b": result_values, "paired_group_bootstrap_percentile_95": intervals,
              "seed": args.seed, "iterations": args.iterations, "private_selection_sha256": private_hash,
              "a_predictions_sha256": digest(ROOT / args.a_run / "predictions.jsonl"),
              "b_predictions_sha256": digest(ROOT / args.b_run / "predictions.jsonl"),
              "script_sha256": digest(Path(__file__)),
              "limitations": ["Exploratory split; source, task, template and language are not isolated.",
                "Paired bootstrap quantifies sampling uncertainty conditional on these models, labels and groups.",
                "Different inputs, parameter counts and training details prevent a causal architecture claim."]}
    (out / "paired_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
