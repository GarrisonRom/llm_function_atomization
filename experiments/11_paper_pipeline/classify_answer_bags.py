#!/usr/bin/env python3
"""Analyze frozen anonymous gradient structures with answer-level weak labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback

import numpy as np

from train_sft_baselines import digest

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def bag_histogram(starts, ends, clusters, k):
    if not (len(starts) == len(ends) == len(clusters)):
        raise ValueError("candidate and assignment lengths differ")
    widths = ends.astype(np.int64) - starts.astype(np.int64)
    good = (clusters >= 0) & (clusters < k)
    if np.any((clusters < -1) | (clusters >= k)):
        raise ValueError("invalid anonymous cluster id")
    valid_widths = np.unique(widths[good])
    if len(valid_widths) == 0:
        return None
    h = np.zeros(k, dtype=np.float64)
    for width in valid_widths:
        vals = clusters[good & (widths == width)]
        h += np.bincount(vals, minlength=k) / len(vals) / len(valid_widths)
    if not np.isfinite(h).all() or abs(h.sum() - 1.0) > 1e-10:
        raise ValueError("invalid answer-level histogram")
    return h


def fit(x, y, cfg):
    if x.ndim != 2 or len(x) != len(y) or len(y) == 0:
        raise ValueError("empty or mismatched classifier input")
    n, d = x.shape
    w = np.zeros((d, 4), dtype=np.float64)
    b = np.zeros(4, dtype=np.float64)
    onehot = np.eye(4, dtype=np.float64)[y]
    prior, stable, logs = None, 0, []
    for step in range(1, cfg["max_steps"] + 1):
        logits = x @ w + b
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        p = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(p[np.arange(n), y], 1e-300)).mean() + cfg["l2"] * np.square(w).sum() / 2
        if not math.isfinite(loss):
            raise ValueError("non-finite classifier loss")
        if step == 1 or step % 100 == 0:
            logs.append({"step": step, "loss": float(loss)})
        stable = stable + 1 if prior is not None and abs(prior - loss) < cfg["loss_tolerance"] else 0
        residual = (p - onehot) / n
        w -= cfg["learning_rate"] * (x.T @ residual + cfg["l2"] * w)
        b -= cfg["learning_rate"] * residual.sum(axis=0)
        prior = loss
        if stable >= cfg["patience"]:
            break
    return w, b, {"steps": step, "early_stopped": stable >= cfg["patience"],
                  "last_preupdate_loss": float(loss), "trace": logs}


def predict(x, w, b):
    logits = x @ w + b
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def metric(y, p, classes, bins):
    m = np.zeros((4, 4), dtype=np.int64)
    if len(y):
        pred = np.argmax(p, axis=1)
        for truth, guess in zip(y, pred, strict=True):
            m[int(truth), int(guess)] += 1
    else:
        pred = np.array([], dtype=np.int64)
    per = {}
    ece, calibration = 0.0, []
    for i, label in enumerate(classes):
        tp, true_n, predicted_n = int(m[i, i]), int(m[i, :].sum()), int(m[:, i].sum())
        precision = tp / predicted_n if predicted_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per[label] = {"tp": tp, "support": true_n, "predicted": predicted_n,
                      "precision": precision, "recall": recall, "f1": f1}
    if len(y):
        confidence = p.max(axis=1)
        assigned = np.minimum((confidence * bins).astype(int), bins - 1)
        for j in range(bins):
            ix = assigned == j
            size = int(ix.sum())
            avg_conf = float(confidence[ix].mean()) if size else None
            acc = float((pred[ix] == y[ix]).mean()) if size else None
            if size:
                ece += size / len(y) * abs(acc - avg_conf)
            calibration.append({"bin": j, "n": size, "accuracy": acc, "mean_confidence": avg_conf})
    return {"evaluated_answers": int(len(y)), "accuracy": float(np.mean(pred == y)) if len(y) else None,
            "confusion_rows_truth_columns_prediction": m.tolist(), "per_class": per,
            "macro_precision": float(np.mean([v["precision"] for v in per.values()])) if len(y) else None,
            "macro_recall": float(np.mean([v["recall"] for v in per.values()])) if len(y) else None,
            "macro_f1": float(np.mean([v["f1"] for v in per.values()])) if len(y) else None,
            "ece": float(ece) if len(y) else None, "ece_bins": calibration,
            "undefined_precision_recall_f1_rule": "zero for empty denominator; macro averages all four classes"}


def lexical(value, dimensions):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    counts = Counter(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))
    vec = np.zeros(dimensions, dtype=np.float64)
    for token, count in counts.items():
        j = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big") % dimensions
        vec[j] += count
    vec = np.log1p(vec)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def group_bootstrap(values, groups, cfg):
    per_group = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        per_group[group].append(float(value))
    means = np.asarray([np.mean(per_group[g]) for g in sorted(per_group)], dtype=np.float64)
    if not len(means):
        return {"material_groups": 0, "group_equal_mean": None, "percentile_95_interval": None}
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    draws = rng.integers(0, len(means), size=(cfg["bootstrap_iterations"], len(means)))
    estimates = means[draws].mean(axis=1)
    return {"material_groups": len(means), "group_equal_mean": float(means.mean()),
            "percentile_95_interval": [float(np.quantile(estimates, .025)), float(np.quantile(estimates, .975))],
            "seed": cfg["bootstrap_seed"], "iterations": cfg["bootstrap_iterations"],
            "unit": "material group; answer mean within group, then equal group mean"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    capture = ROOT / cfg["gradient_output_directory"] / cfg["capture_name"]
    clusters = ROOT / cfg["structure_directory"] / "clusters"
    projection = ROOT / cfg["structure_directory"] / "projection"
    state = json.loads((clusters / "status.json").read_text(encoding="utf-8"))
    summary = json.loads((clusters / "summary.json").read_text(encoding="utf-8"))
    capstate = json.loads((capture / "status.json").read_text(encoding="utf-8"))
    provenance = json.loads((capture / "provenance.json").read_text(encoding="utf-8"))
    if state.get("status") != "complete" or summary.get("status") != "anonymous_structure_frozen":
        raise ValueError("complete frozen anonymous structure required before reading labels")
    center = clusters / f"centers_k{summary['selected_k']:02d}_seed{summary['selected_seed']}.npy"
    if (digest(center) != summary["selected_centers_sha256"] or
            digest(clusters / "model_selection.json") != summary["model_selection_sha256"] or
            digest(clusters / "assignment_digests.jsonl") != summary["assignment_digests_sha256"] or
            digest(capture / "anonymous_answers.jsonl") != summary["anonymous_answers_sha256"] or
            digest(projection / "manifest.json") != summary["projection_manifest_sha256"] or
            capstate.get("status") != "complete"):
        raise ValueError("frozen structure provenance changed")
    bags = [json.loads(x) for x in (capture / "anonymous_answers.jsonl").open(encoding="utf-8")]
    entries = [json.loads(x) for x in (clusters / "assignment_digests.jsonl").open(encoding="utf-8")]
    if len(entries) != len(bags) or len({x["anonymous_answer_id"] for x in entries}) != len(bags):
        raise ValueError("assignment hash count or uniqueness failure")
    if {x["anonymous_answer_id"] for x in entries} != {x["anonymous_answer_id"] for x in bags}:
        raise ValueError("assignment hashes and anonymous answers differ")
    for entry in entries:
        path = clusters / "anonymous_assignments" / (entry["anonymous_answer_id"] + ".npz")
        if digest(path) != entry["sha256"]:
            raise ValueError("anonymous assignment changed")
    # Private labels are deliberately opened only after all frozen artifacts pass.
    private = ROOT / cfg["gradient_output_directory"] / "plan/private_selection.jsonl"
    if digest(private) != provenance["selection_sha256"]:
        raise ValueError("private selection differs from capture provenance")
    label_rows = [json.loads(x) for x in private.open(encoding="utf-8")]
    lookup = {x["anonymous_answer_id"]: x for x in label_rows}
    if len(lookup) != len(label_rows) or set(lookup) != {b["anonymous_answer_id"] for b in bags}:
        raise ValueError("private labels do not align to anonymous answers")
    for b in bags:
        r = lookup[b["anonymous_answer_id"]]
        if r["partition"] != b["partition"]:
            raise ValueError("private and anonymous partition differ")
    groups = defaultdict(set)
    for row in label_rows:
        groups[row["material_group_id"]].add(row["partition"])
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError("material groups leak across gradient partitions")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        k = summary["selected_k"]
        examples = []
        for j, bag in enumerate(bags):
            aid = bag["anonymous_answer_id"]
            row = lookup[aid]
            seq = capture / "sequences" / aid
            meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
            if digest(seq / "span_index.npz") != meta["span_index_sha256"]:
                raise ValueError("capture span index changed")
            with np.load(seq / "span_index.npz", allow_pickle=False) as s, np.load(
                    clusters / "anonymous_assignments" / (aid + ".npz"), allow_pickle=False) as a:
                h = bag_histogram(s["start"], s["end"], a["cluster_id"], k)
            op = row.get("operation")
            if op not in cfg["operations"]:
                raise ValueError("missing or unknown answer-level function label")
            examples.append({"aid": aid, "group": row["material_group_id"], "partition": row["partition"],
                "operation": op, "y": cfg["operations"].index(op), "h": h,
                "length": int(bag["answer_length"]), "stratum": str(row.get("stratum", "")),
                "family": str(row.get("task_family", "")), "language": str(row.get("language", "")),
                "input": row.get("input", ""), "target": row.get("target", "")})
            if j % 200 == 0:
                atomic(status, {"status": "building_answer_histograms", "answers": j + 1, "total": len(bags),
                                "elapsed_seconds": round(time.monotonic() - started, 1)})
        train = [r for r in examples if r["partition"] == cfg["training_partition"] and r["h"] is not None]
        if not train or set(r["y"] for r in train) != set(range(4)):
            raise ValueError("training bags do not include all four functions")
        train_categories = {field: sorted({r[field] for r in train}) for field in ("stratum", "family", "language")}
        metadata_columns = [(field, value) for field, values in train_categories.items() for value in values]
        def feature(r, kind):
            if kind == "anonymous_structure":
                return r["h"]
            if kind == "length":
                return np.asarray([math.log1p(r["length"]) / 10.0], dtype=np.float64)
            if kind == "metadata":
                return np.asarray([math.log1p(r["length"]) / 10.0] +
                                  [float(r[field] == value) for field, value in metadata_columns], dtype=np.float64)
            if kind in ("input_text", "answer_text"):
                return lexical(r["input" if kind == "input_text" else "target"], cfg["text_hash_dimensions"])
            raise ValueError("unknown feature")
        outputs, models, row_predictions = {}, {}, {}
        partitions = (cfg["training_partition"], cfg["development_partition"], cfg["confirmation_partition"])
        for kind in ("anonymous_structure", "length", "metadata", "input_text", "answer_text"):
            atomic(status, {"status": "fitting_answer_classifier", "feature": kind,
                            "elapsed_seconds": round(time.monotonic() - started, 1)})
            x = np.stack([feature(r, kind) for r in train])
            y = np.asarray([r["y"] for r in train], dtype=np.int64)
            w, b, trainlog = fit(x, y, cfg)
            np.savez_compressed(out / (kind + "_model.npz"), weights=w, bias=b)
            models[kind] = {"weight_shape": list(w.shape), "training": trainlog}
            outputs[kind] = {}
            row_predictions[kind] = {}
            for partition in partitions:
                all_rows = [r for r in examples if r["partition"] == partition]
                usable = [r for r in all_rows if r["h"] is not None]
                p = predict(np.stack([feature(r, kind) for r in usable]), w, b) if usable else np.zeros((0, 4))
                yy = np.asarray([r["y"] for r in usable], dtype=np.int64)
                report = metric(yy, p, cfg["operations"], cfg["ece_bins"])
                report.update({"eligible_labeled_answers": len(all_rows), "unclassifiable": len(all_rows) - len(usable),
                               "coverage": len(usable) / len(all_rows) if all_rows else None})
                if partition == cfg["confirmation_partition"]:
                    report["material_group_bootstrap_accuracy"] = group_bootstrap(
                        (np.argmax(p, axis=1) == yy).astype(int), [r["group"] for r in usable], cfg)
                    report["by_source"] = {}
                    for src in sorted({r["stratum"] for r in usable}):
                        ix = np.asarray([r["stratum"] == src for r in usable])
                        report["by_source"][src] = metric(yy[ix], p[ix], cfg["operations"], cfg["ece_bins"])
                outputs[kind][partition] = report
                for r, probs in zip(usable, p.tolist(), strict=True):
                    row_predictions[kind][r["aid"]] = probs
        majority = Counter(r["y"] for r in train)
        majority_label = min(range(4), key=lambda i: (-majority[i], i))
        for partition in partitions:
            all_rows = [r for r in examples if r["partition"] == partition]
            usable = [r for r in all_rows if r["h"] is not None]
            yy = np.asarray([r["y"] for r in usable], dtype=np.int64)
            p = np.zeros((len(usable), 4))
            p[:, majority_label] = 1.0
            report = metric(yy, p, cfg["operations"], cfg["ece_bins"])
            report.update({"eligible_labeled_answers": len(all_rows), "unclassifiable": len(all_rows) - len(usable),
                           "coverage": len(usable) / len(all_rows) if all_rows else None})
            outputs.setdefault("majority", {})[partition] = report
        heldout = []
        confirm = [r for r in examples if r["partition"] == cfg["confirmation_partition"] and r["h"] is not None]
        for src in sorted({r["stratum"] for r in confirm}):
            fit_rows = [r for r in train if r["stratum"] != src]
            test_rows = [r for r in confirm if r["stratum"] == src]
            if not fit_rows or not test_rows:
                continue
            w, b, log = fit(np.stack([r["h"] for r in fit_rows]), np.asarray([r["y"] for r in fit_rows]), cfg)
            p = predict(np.stack([r["h"] for r in test_rows]), w, b)
            rec = metric(np.asarray([r["y"] for r in test_rows]), p, cfg["operations"], cfg["ece_bins"])
            rec.update({"heldout_source": src, "training_answers": len(fit_rows),
                        "training_class_counts": dict(Counter(r["operation"] for r in fit_rows)),
                        "training": log})
            heldout.append(rec)
        paired_shortcuts = {}
        for other in ("length", "metadata", "input_text", "answer_text"):
            paired = [r for r in confirm if r["aid"] in row_predictions["anonymous_structure"] and
                      r["aid"] in row_predictions[other]]
            differences = [int(np.argmax(row_predictions["anonymous_structure"][r["aid"]]) == r["y"]) -
                           int(np.argmax(row_predictions[other][r["aid"]]) == r["y"]) for r in paired]
            paired_shortcuts[other] = {"paired_answers": len(paired), **group_bootstrap(
                differences, [r["group"] for r in paired], cfg)}
        model = np.load(out / "anonymous_structure_model.npz", allow_pickle=False)
        weights = model["weights"]
        association = weights - (weights.sum(axis=1, keepdims=True) - weights) / 3.0
        with (out / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for r in examples:
                rec = {key: r[key] for key in ("aid", "group", "partition", "operation", "stratum", "family", "language", "length")}
                rec["histogram"] = None if r["h"] is None else r["h"].tolist()
                rec["probabilities"] = {kind: vals.get(r["aid"]) for kind, vals in row_predictions.items()}
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        result = {"status": "answer_level_weak_supervision_complete", "models": models, "metrics": outputs,
                  "leave_source_out": heldout, "class_order": cfg["operations"],
                  "paired_confirmation_accuracy_difference_vs_shortcuts": paired_shortcuts,
                  "cluster_relative_coefficients": association.tolist(),
                  "metadata_columns": metadata_columns,
                  "partition_counts": dict(Counter(r["partition"] for r in examples)),
                  "limitations": ["Answer-level labels do not establish span-level truth.",
                    "Unseen source, language and template are not interchangeable controls; inspect class coverage.",
                    "Metadata language field can contain a domain marker.",
                    "Input and reference text may reveal instructions, templates, source and function.",
                    "Model-coordinate attribution and parameter interventions are not established by classifier coefficients.",
                    "Confirmation is exploratory: source rights, semantic quality and cross-dataset near-duplicates remain under review."]}
        atomic(out / "summary.json", result)
        atomic(out / "manifest.json", {"status": "complete", "summary_sha256": digest(out / "summary.json"),
            "predictions_sha256": digest(out / "predictions.jsonl"),
            "model_sha256": {kind: digest(out / (kind + "_model.npz")) for kind in models},
            "anonymous_structure_summary_sha256": digest(clusters / "summary.json"),
            "private_selection_sha256": digest(private), "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)), "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "answers": len(examples),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
