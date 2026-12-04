#!/usr/bin/env python3
"""Count-matched supervised source exposure on previously frozen anonymous features."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from classify_answer_bags import atomic, metric
from classify_span_mil import FeatureReader, SpanMIL, digest, model_output, read_jsonl, train

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["produce", "judge", "choose", "change"]


def ordering(seed, source, operation, role, aid):
    raw = "|".join((seed, source, operation, role, aid)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), aid


def paired_bootstrap(rows, seed, repeats):
    """Answers determine the statistic; materials are resampled as groups."""
    if not rows:
        raise ValueError("no paired evaluation answers")
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    groups = sorted(by_group)
    total = np.array([len(by_group[g]) for g in groups], dtype=np.int64)
    old = np.array([sum(r["old_correct"] for r in by_group[g]) for g in groups], dtype=np.int64)
    new = np.array([sum(r["new_correct"] for r in by_group[g]) for g in groups], dtype=np.int64)
    delta = float((new.sum() - old.sum()) / total.sum())
    rng = np.random.Generator(np.random.PCG64(seed))
    vals = []
    for _ in range(repeats):
        sample = rng.integers(0, len(groups), size=len(groups))
        denom = int(total[sample].sum())
        if denom:
            vals.append(float((new[sample].sum() - old[sample].sum()) / denom))
    ci = np.quantile(vals, [0.025, 0.975], method="linear").tolist() if vals else None
    return {"answers": int(total.sum()), "material_groups": len(groups),
            "old_correct": int(old.sum()), "new_correct": int(new.sum()),
            "old_accuracy_or_single_class_recall": float(old.sum() / total.sum()),
            "new_accuracy_or_single_class_recall": float(new.sum() / total.sum()),
            "new_minus_old": delta, "paired_group_bootstrap_95pct": ci,
            "bootstrap_seed": seed, "bootstrap_repeats": repeats,
            "bootstrap_valid_repeats": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config = ROOT / args.config
    cfg = json.loads(config.read_text(encoding="utf-8"))
    old_config = ROOT / cfg["parent_config"]
    previous_cfg = json.loads(old_config.read_text(encoding="utf-8"))
    if previous_cfg["class_order"] != CLASSES:
        raise ValueError("unexpected class order")
    if cfg["replacement_fraction"] != 0.5:
        raise ValueError("fraction differs from preregistered half replacement")
    if cfg["sources"] != ["anli", "coedit"]:
        raise ValueError("unexpected source list")
    base = ROOT / previous_cfg["experiment_root"]
    cap = base / "gradient_capture" / previous_cfg["capture_name"]
    structure = base / previous_cfg["structure_name"]
    projection, clusters = structure / "projection", structure / "clusters"
    baseline = base / previous_cfg["baseline_name"]
    original = base / previous_cfg["original_classifier_name"]
    old = ROOT / cfg["parent_output"]
    private = base / "gradient_capture/plan/private_selection.jsonl"
    parent_manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    parent_summary = json.loads((old / "summary.json").read_text(encoding="utf-8"))
    sm = json.loads((clusters / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    bm = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    om = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    center = clusters / f"centers_k{sm['selected_k']:02d}_seed{sm['selected_seed']}.npy"
    checks = [
        (old_config, parent_manifest["config_sha256"]),
        (old / "summary.json", parent_manifest["summary_sha256"]),
        (private, parent_manifest["selection_sha256"]),
        (clusters / "summary.json", parent_manifest["structure_summary_sha256"]),
        (ROOT / "experiments/11_paper_pipeline/train_mil_source_holdout.py", parent_manifest["script_sha256"]),
        (ROOT / "experiments/11_paper_pipeline/classify_span_mil.py", om["script_sha256"]),
        (center, sm["selected_centers_sha256"]),
        (clusters / "assignment_digests.jsonl", sm["assignment_digests_sha256"]),
        (projection / "manifest.json", sm["projection_manifest_sha256"]),
        (projection / "sequence_digests.jsonl", pm["sequence_digests_sha256"]),
        (cap / "anonymous_answers.jsonl", sm["anonymous_answers_sha256"]),
        (baseline / "predictions.jsonl", bm["predictions_sha256"]),
        (private, bm["private_selection_sha256"]),
    ]
    if parent_manifest["status"] != "complete" or parent_summary["status"] != "complete":
        raise ValueError("parent experiment not complete")
    if sm["status"] != "anonymous_structure_frozen" or sm["selected_k"] != 16 or pm["dimension"] != 8192:
        raise ValueError("frozen structure mismatch")
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError("artifact hash mismatch: " + str(path))
    for source in cfg["sources"]:
        prior = parent_summary["source_holdouts"][source]
        if digest(old / source / "heldout_predictions.jsonl") != prior["predictions_sha256"]:
            raise ValueError("prior predictions differ: " + source)
        if digest(old / source / "span_mil_best.pt") != prior["checkpoint_sha256"]:
            raise ValueError("prior model differs: " + source)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < previous_cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU memory")
    if previous_cfg["gpu_max_memory_fraction"] > .30 or previous_cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource contract violated")
    if shutil.disk_usage(base).free < previous_cfg["disk_min_remaining_gib"] * 1024**3:
        raise RuntimeError("disk reserve unavailable")
    torch.cuda.set_per_process_memory_fraction(previous_cfg["gpu_max_memory_fraction"])
    torch.set_num_threads(2)
    device = torch.device("cuda")

    labels = {r["anonymous_answer_id"]: r for r in read_jsonl(private)}
    prior_bags = {r["aid"]: r for r in read_jsonl(baseline / "predictions.jsonl")}
    bags = read_jsonl(cap / "anonymous_answers.jsonl")
    if len(labels) != len(bags) or {r["anonymous_answer_id"] for r in bags} != set(labels) or set(labels) != set(prior_bags):
        raise ValueError("answer IDs missing or duplicated")
    examples, groups = [], defaultdict(set)
    for bag in bags:
        aid = bag["anonymous_answer_id"]
        row, prior = labels[aid], prior_bags[aid]
        if row["partition"] != bag["partition"] or row["operation"] != prior["operation"]:
            raise ValueError("partition or label mismatch")
        source = row.get("source_dataset")
        if not isinstance(source, str) or not source:
            raise ValueError("source missing")
        hist = np.asarray(prior["histogram"], dtype=np.float64)
        if hist.shape != (16,) or not np.isfinite(hist).all():
            raise ValueError("histogram invalid")
        groups[row["material_group_id"]].add(row["partition"])
        examples.append({"aid": aid, "group": row["material_group_id"], "partition": row["partition"],
                         "operation": row["operation"], "y": CLASSES.index(row["operation"]),
                         "hist": hist, "length": bag["answer_length"], "source": source})
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError("material group crosses data partitions")
    reader = FeatureReader(cap, projection, clusters, examples)
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    status = out / "status.json"
    results = {}
    try:
        for source in cfg["sources"]:
            train0 = [r for r in examples if r["partition"] == previous_cfg["training_partition"] and r["source"] != source]
            dev = [r for r in examples if r["partition"] == previous_cfg["development_partition"] and r["source"] != source]
            held = [r for r in examples if r["partition"] == previous_cfg["confirmation_partition"] and r["source"] == source]
            source_train = [r for r in examples if r["partition"] == previous_cfg["training_partition"] and r["source"] == source]
            prior = parent_summary["source_holdouts"][source]
            if not train0 or not dev or not held or not source_train:
                raise ValueError("empty partition for " + source)
            if len(train0) != prior["training_answers"] or dict(Counter(r["operation"] for r in train0)) != prior["training_class_counts"]:
                raise ValueError("prior supervised training composition differs")
            if len(dev) != prior["development_answers"] or dict(Counter(r["operation"] for r in dev)) != prior["development_class_counts"]:
                raise ValueError("prior supervised development composition differs")
            train1, swaps = list(train0), []
            for operation in CLASSES:
                positions = [i for i, r in enumerate(train0) if r["operation"] == operation]
                candidates = [r for r in source_train if r["operation"] == operation]
                count = min(len(positions) // 2, len(candidates))
                positions.sort(key=lambda i: ordering(cfg["selection_seed"], source, operation, "remove", train0[i]["aid"]))
                candidates.sort(key=lambda r: ordering(cfg["selection_seed"], source, operation, "insert", r["aid"]))
                for pos, incoming in zip(positions[:count], candidates[:count], strict=True):
                    removed = train0[pos]
                    train1[pos] = incoming
                    swaps.append({"slot": pos, "operation": operation, "removed_aid": removed["aid"],
                                  "removed_group": removed["group"], "inserted_aid": incoming["aid"],
                                  "inserted_group": incoming["group"]})
            if not swaps or len(train1) != len(train0) or len({r["aid"] for r in train1}) != len(train1):
                raise ValueError("invalid replacement list")
            if Counter(r["operation"] for r in train1) != Counter(r["operation"] for r in train0):
                raise ValueError("class counts differ")
            if any(a["operation"] != b["operation"] for a, b in zip(train0, train1, strict=True)):
                raise ValueError("replacements do not preserve class by slot")
            old_predictions = {r["aid"]: r for r in read_jsonl(old / source / "heldout_predictions.jsonl")}
            if set(old_predictions) != {r["aid"] for r in held}:
                raise ValueError("prior heldout IDs do not match")
            if any(old_predictions[r["aid"]]["group"] != r["group"] or
                   old_predictions[r["aid"]]["operation"] != r["operation"] for r in held):
                raise ValueError("prior heldout label or material differs")
            run = out / source
            run.mkdir()
            with (run / "training_swaps.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
                for swap in swaps:
                    fh.write(json.dumps(swap, ensure_ascii=False, separators=(",", ":")) + "\n")
            torch.manual_seed(previous_cfg["seed"])
            torch.cuda.manual_seed_all(previous_cfg["seed"])
            model = SpanMIL(previous_cfg["hidden_dimensions"]).to(device)
            atomic(status, {"status": "training", "source": source, "completed_sources": list(results),
                            "swaps": len(swaps), "elapsed_seconds": round(time.monotonic()-start, 1)})
            description = train("span_mil", model, train1, dev, reader, previous_cfg,
                                run, run / "train_status.json", device)
            paired = []
            y, new_probs, old_probs = [], [], []
            with torch.no_grad():
                for row in held:
                    logits, _ = model_output(model, "span_mil", row, reader, device)
                    if logits is None:
                        raise ValueError("missing heldout prediction")
                    p1 = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64)
                    p0 = np.asarray(old_predictions[row["aid"]]["probabilities"], dtype=np.float64)
                    if p0.shape != (4,) or p1.shape != (4,) or not np.isfinite(p0).all() or not np.isfinite(p1).all():
                        raise ValueError("bad probabilities")
                    y.append(row["y"]); old_probs.append(p0); new_probs.append(p1)
                    paired.append({"aid": row["aid"], "group": row["group"], "operation": row["operation"],
                                   "old_probabilities": p0.tolist(), "new_probabilities": p1.tolist(),
                                   "old_correct": int(np.argmax(p0) == row["y"]),
                                   "new_correct": int(np.argmax(p1) == row["y"])})
            with (run / "paired_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
                for row in paired:
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            old_metrics = metric(np.asarray(y), np.stack(old_probs), CLASSES, 10)
            new_metrics = metric(np.asarray(y), np.stack(new_probs), CLASSES, 10)
            results[source] = {"training_answers_per_condition": len(train0),
                               "training_class_counts_per_condition": dict(Counter(r["operation"] for r in train0)),
                               "development_answers_same_in_both": len(dev), "swaps": len(swaps),
                               "swaps_by_operation": dict(Counter(r["operation"] for r in swaps)),
                               "old_selected_epoch": prior["selected_epoch"], "new_selected_epoch": description["selected_epoch"],
                               "old_metrics": old_metrics, "new_metrics": new_metrics,
                               "paired": paired_bootstrap(paired, cfg["bootstrap_seed"], cfg["bootstrap_repeats"]),
                               "new_history": description["history"],
                               "swaps_sha256": digest(run / "training_swaps.jsonl"),
                               "paired_predictions_sha256": digest(run / "paired_predictions.jsonl"),
                               "new_checkpoint_sha256": digest(run / "span_mil_best.pt")}
            atomic(out / "partial_summary.json", {"status": "in_progress", "results": results})
            del model
        summary = {"status": "complete", "results": results,
                   "limitations": ["supervised exposure is count-matched by class, not a source-only intervention",
                                   "anonymous structure already saw held-out sources without labels",
                                   "prior structure selection was posthoc, confirmation set reused",
                                   "single seed; source-specific holdouts contain one function",
                                   "this is not language-model task quality or an SFT intervention"]}
        atomic(out / "summary.json", summary)
        atomic(out / "manifest.json", {"status": "complete", "config_sha256": digest(config),
               "script_sha256": digest(Path(__file__)), "parent_manifest_sha256": digest(old / "manifest.json"),
               "input_selection_sha256": digest(private), "summary_sha256": digest(out / "summary.json"),
               "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "completed_sources": list(results),
                        "elapsed_seconds": round(time.monotonic()-start, 1),
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated()/1024**3, 3)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "completed_sources": list(results), "elapsed_seconds": round(time.monotonic()-start, 1)})
        raise


if __name__ == "__main__":
    main()
