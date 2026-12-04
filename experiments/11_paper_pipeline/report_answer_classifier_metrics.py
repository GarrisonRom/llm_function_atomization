#!/usr/bin/env python3
"""Additional answer-level metrics for an existing frozen classifier run."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("produce", "judge", "choose", "change")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def mean_defined(values):
    defined = [x for x in values if x is not None]
    return float(np.mean(defined)) if defined else None


def binary_auc(scores, positive):
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if not n_pos or not n_neg:
        return None
    order = np.argsort(scores, kind="stable")
    s = scores[order]
    ranks = np.empty(len(s), dtype=np.float64)
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and s[end] == s[start]:
            end += 1
        ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    rank_sum = float(ranks[positive[order]].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(scores, positive):
    n_pos = int(positive.sum())
    if not n_pos or n_pos == len(positive):
        return None
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], positive[order]
    tp, seen, result, start = 0, 0, 0.0, 0
    while start < len(s):
        end = start + 1
        while end < len(s) and s[end] == s[start]:
            end += 1
        new_tp = int(y[start:end].sum())
        tp += new_tp
        seen = end
        result += (new_tp / n_pos) * (tp / seen)
        start = end
    return float(result)


def scores_from_confusion(m):
    n = int(m.sum())
    rows, cols = m.sum(axis=1), m.sum(axis=0)
    per = {}
    for c, name in enumerate(CLASSES):
        tp = int(m[c, c])
        fn = int(rows[c] - tp)
        fp = int(cols[c] - tp)
        tn = n - tp - fn - fp
        per[name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": int(rows[c]),
            "predicted": int(cols[c]), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "false_positive_rate": ratio(fp, fp + tn), "false_negative_rate": ratio(fn, fn + tp),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    macro = {key: mean_defined([per[c][key] for c in CLASSES])
             for key in ("precision", "recall", "specificity", "false_positive_rate", "false_negative_rate", "f1")}
    macro["classes_with_support"] = sum(per[c]["support"] > 0 for c in CLASSES)
    tp_sum = int(np.trace(m))
    fp_sum = sum(per[c]["fp"] for c in CLASSES)
    fn_sum = sum(per[c]["fn"] for c in CLASSES)
    weighted_f1 = (sum((per[c]["f1"] or 0.0) * per[c]["support"] for c in CLASSES) / n) if n else None
    return {"answers": n, "correct": tp_sum, "errors": n - tp_sum,
            "accuracy": ratio(tp_sum, n), "error_rate": ratio(n - tp_sum, n),
            "confusion_rows_truth_columns_prediction": m.tolist(), "per_class": per, "macro": macro,
            "balanced_accuracy_present_classes": macro["recall"], "weighted_f1": weighted_f1,
            "micro_precision": ratio(tp_sum, tp_sum + fp_sum),
            "micro_recall": ratio(tp_sum, tp_sum + fn_sum),
            "micro_f1": ratio(2 * tp_sum, 2 * tp_sum + fp_sum + fn_sum)}


def evaluate(y, p):
    n = len(y)
    if n == 0:
        return None
    pred = np.argmax(p, axis=1)
    m = np.zeros((4, 4), dtype=np.int64)
    np.add.at(m, (y, pred), 1)
    report = scores_from_confusion(m)
    ece, bins = 0.0, []
    confidence = p.max(axis=1)
    index = np.minimum((confidence * 10).astype(int), 9)
    for j in range(10):
        hit = index == j
        count = int(hit.sum())
        acc = float(np.mean(pred[hit] == y[hit])) if count else None
        conf = float(np.mean(confidence[hit])) if count else None
        if count:
            ece += count / n * abs(acc - conf)
        bins.append({"bin": j, "count": count, "accuracy": acc, "mean_confidence": conf})
    onehot = np.eye(4, dtype=np.float64)[y]
    report["probability_metrics"] = {
        "ece_10_equal_width_bins": float(ece), "ece_bins": bins,
        "mean_max_confidence": float(confidence.mean()),
        "multiclass_brier_sum_over_classes": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "negative_log_likelihood": float(-np.mean(np.log(np.maximum(p[np.arange(n), y], 1e-300)))),
        "per_class_one_vs_rest": {},
    }
    for c, name in enumerate(CLASSES):
        positive = y == c
        report["probability_metrics"]["per_class_one_vs_rest"][name] = {
            "roc_auc": binary_auc(p[:, c], positive), "average_precision": average_precision(p[:, c], positive),
            "positive": int(positive.sum()), "negative": int(n - positive.sum())}
    report["probability_metrics"]["macro_roc_auc_defined_classes"] = mean_defined([
        report["probability_metrics"]["per_class_one_vs_rest"][name]["roc_auc"] for name in CLASSES])
    report["probability_metrics"]["macro_average_precision_defined_classes"] = mean_defined([
        report["probability_metrics"]["per_class_one_vs_rest"][name]["average_precision"] for name in CLASSES])
    return report


def group_bootstrap(y, p, groups, iterations, seed):
    group_matrices = {}
    pred = np.argmax(p, axis=1)
    for truth, guess, group in zip(y, pred, groups, strict=True):
        m = group_matrices.setdefault(group, np.zeros((4, 4), dtype=np.int64))
        m[truth, guess] += 1
    matrices = np.stack([group_matrices[g] for g in sorted(group_matrices)])
    rng = np.random.Generator(np.random.PCG64(seed))
    vals = {"accuracy": [], "macro_f1_all_four_present": [], "balanced_accuracy_all_four_present": []}
    for _ in range(iterations):
        chosen = rng.integers(0, len(matrices), size=len(matrices))
        summary = scores_from_confusion(matrices[chosen].sum(axis=0))
        vals["accuracy"].append(summary["accuracy"])
        if summary["macro"]["classes_with_support"] == 4:
            vals["macro_f1_all_four_present"].append(summary["macro"]["f1"])
            vals["balanced_accuracy_all_four_present"].append(summary["balanced_accuracy_present_classes"])
    return {"resampling_unit": "material_group_id", "group_count": len(matrices),
            "aggregation": "sample groups with replacement and pool their answers, retaining group multiplicity",
            "iterations": iterations, "seed": seed,
            "percentile_95": {k: {"lower": float(np.quantile(v, .025)) if v else None,
                                   "upper": float(np.quantile(v, .975)) if v else None,
                                   "valid_replicates": len(v)} for k, v in vals.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", required=True)
    parser.add_argument("--private-selection", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--partition", default="gradient_confirmation")
    parser.add_argument("--feature", default="anonymous_structure")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    if args.bootstrap_iterations < 1:
        raise ValueError("bootstrap iterations must be positive")
    run = ROOT / args.run_directory
    private = ROOT / args.private_selection
    out = ROOT / args.output_directory
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    pred_file = run / "predictions.jsonl"
    if (manifest.get("status") != "complete" or digest(pred_file) != manifest["predictions_sha256"] or
            digest(private) != manifest["private_selection_sha256"]):
        raise ValueError("prediction or private-selection provenance changed")
    private_rows = [json.loads(line) for line in private.open(encoding="utf-8")]
    private_by_id = {x["anonymous_answer_id"]: x for x in private_rows}
    if len(private_by_id) != len(private_rows):
        raise ValueError("duplicate private answer id")
    selected, skipped = [], 0
    for line in pred_file.open(encoding="utf-8"):
        row = json.loads(line)
        if row["partition"] != args.partition:
            continue
        original = private_by_id.get(row["aid"])
        if not original or original["operation"] != row["operation"] or original["partition"] != row["partition"]:
            raise ValueError("answer metadata mismatch")
        probs = row["probabilities"].get(args.feature)
        if probs is None:
            skipped += 1
            continue
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (4,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1.0, atol=1e-9):
            raise ValueError("invalid probability vector")
        selected.append({"aid": row["aid"], "y": CLASSES.index(row["operation"]), "p": p,
                         "group": str(original["material_group_id"]),
                         "source_dataset": str(original.get("source_dataset", ""))})
    if not selected or len({x["aid"] for x in selected}) != len(selected):
        raise ValueError("empty or duplicate selected predictions")
    y = np.asarray([x["y"] for x in selected], dtype=np.int64)
    p = np.stack([x["p"] for x in selected])
    groups = [x["group"] for x in selected]
    by_source = {}
    for source in sorted({x["source_dataset"] for x in selected}):
        mask = np.asarray([x["source_dataset"] == source for x in selected])
        by_source[source] = evaluate(y[mask], p[mask])
    result = {
        "status": "complete", "feature": args.feature, "partition": args.partition,
        "class_order": list(CLASSES), "predictions_sha256": digest(pred_file),
        "private_selection_sha256": digest(private), "script_sha256": digest(Path(__file__)),
        "eligible_answers": len(selected) + skipped, "missing_predictions": skipped,
        "overall": evaluate(y, p), "by_source_dataset_descriptive_only": by_source,
        "material_group_bootstrap": group_bootstrap(y, p, groups, args.bootstrap_iterations, args.seed),
        "undefined_metric_rule": "null when its denominator is zero; macro averages defined classes and reports support",
        "interpretation": ["Labels are answer-level weak labels, not span-level ground truth.",
                           "The source breakdown is descriptive; it is not leave-one-source-out training.",
                           "The ARI threshold and confirmation analysis are post hoc exploratory.",
                           "One-vs-rest AUROC and average precision use softmax scores, not task correctness."]}
    out.mkdir(parents=True, exist_ok=False)
    (out / "extended_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "answers": len(selected), "output": str(out),
                      "accuracy": result["overall"]["accuracy"], "macro_f1": result["overall"]["macro"]["f1"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
