#!/usr/bin/env python3
"""Retrain answer-label MIL with source holdouts on an already frozen structure."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = ROOT / args.config
    cfg = json.loads(config.read_text(encoding="utf-8"))
    base = ROOT / cfg["experiment_root"]
    cap = base / "gradient_capture" / cfg["capture_name"]
    structure = base / cfg["structure_name"]
    projection, clusters = structure / "projection", structure / "clusters"
    baseline, original = base / cfg["baseline_name"], base / cfg["original_classifier_name"]
    private = base / "gradient_capture/plan/private_selection.jsonl"
    sm = json.loads((clusters / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    bm = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    om = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    center = clusters / f"centers_k{sm['selected_k']:02d}_seed{sm['selected_seed']}.npy"
    checks = [(center, sm["selected_centers_sha256"]),
              (clusters / "assignment_digests.jsonl", sm["assignment_digests_sha256"]),
              (projection / "manifest.json", sm["projection_manifest_sha256"]),
              (projection / "sequence_digests.jsonl", pm["sequence_digests_sha256"]),
              (cap / "anonymous_answers.jsonl", sm["anonymous_answers_sha256"]),
              (baseline / "predictions.jsonl", bm["predictions_sha256"]),
              (private, bm["private_selection_sha256"]),
              (original / "predictions.jsonl", om["predictions_sha256"])]
    if sm["status"] != "anonymous_structure_frozen" or sm["selected_k"] != 16 or pm["dimension"] != 8192:
        raise ValueError("frozen structure unavailable")
    for p, sha in checks:
        if digest(p) != sha:
            raise ValueError("artifact hash differs: " + str(p))
    if cfg["gpu_max_memory_fraction"] > .30 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource settings outside contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    if shutil.disk_usage(base).free < cfg["disk_min_remaining_gib"] * 1024**3:
        raise RuntimeError("disk reserve reached")
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
    torch.set_num_threads(2)
    device = torch.device("cuda")
    labels = {r["anonymous_answer_id"]: r for r in read_jsonl(private)}
    previous = {r["aid"]: r for r in read_jsonl(baseline / "predictions.jsonl")}
    original_predictions = {r["aid"]: r for r in read_jsonl(original / "predictions.jsonl")}
    bags = read_jsonl(cap / "anonymous_answers.jsonl")
    if not ({r["anonymous_answer_id"] for r in bags} == set(labels) == set(previous) == set(original_predictions)):
        raise ValueError("input answer ID sets differ")
    examples, groups = [], defaultdict(set)
    for bag in bags:
        aid = bag["anonymous_answer_id"]
        row, prior = labels[aid], previous[aid]
        source = row.get("source_dataset")
        if not isinstance(source, str) or not source:
            raise ValueError("missing source label")
        if row["partition"] != bag["partition"] or row["operation"] != prior["operation"]:
            raise ValueError("label or partition mismatch")
        hist = prior["histogram"]
        if hist is None or len(hist) != 16 or not np.isfinite(hist).all():
            raise ValueError("missing histogram")
        groups[row["material_group_id"]].add(row["partition"])
        examples.append({"aid": aid, "group": row["material_group_id"], "partition": row["partition"],
            "operation": row["operation"], "y": cfg["class_order"].index(row["operation"]),
            "hist": np.asarray(hist, dtype=np.float64), "length": bag["answer_length"], "source": source})
    if any(len(partitions) > 1 for partitions in groups.values()):
        raise ValueError("material group crosses partitions")
    reader = FeatureReader(cap, projection, clusters, examples)
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        results = {}
        for source in cfg["heldout_sources"]:
            train_rows = [r for r in examples if r["partition"] == cfg["training_partition"] and r["source"] != source]
            dev_rows = [r for r in examples if r["partition"] == cfg["development_partition"] and r["source"] != source]
            test_rows = [r for r in examples if r["partition"] == cfg["confirmation_partition"] and r["source"] == source]
            if not train_rows or not dev_rows or not test_rows or set(r["y"] for r in train_rows) != set(range(4)):
                raise ValueError("source holdout missing data or a training class: " + source)
            tag = source.replace("/", "__")
            run = out / tag; run.mkdir()
            torch.manual_seed(cfg["seed"]); torch.cuda.manual_seed_all(cfg["seed"])
            model = SpanMIL(cfg["hidden_dimensions"]).to(device)
            atomic(status, {"status": "training", "heldout_source": source, "completed_sources": list(results),
                            "elapsed_seconds": round(time.monotonic()-started,1)})
            description = train("span_mil", model, train_rows, dev_rows, reader, cfg, run, run / "status.json", device)
            y, pred, reference, per = [], [], [], []
            with torch.no_grad():
                for r in test_rows:
                    logits, _ = model_output(model, "span_mil", r, reader, device)
                    if logits is None:
                        raise ValueError("heldout answer not classifiable")
                    prob = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64)
                    ref = np.asarray(original_predictions[r["aid"]]["probabilities"]["span_mil"], dtype=np.float64)
                    y.append(r["y"]); pred.append(prob); reference.append(ref)
                    per.append({"aid": r["aid"], "group": r["group"], "operation": r["operation"],
                                "probabilities": prob.tolist(), "original_classifier_probabilities": ref.tolist()})
            y, pred, reference = np.asarray(y), np.asarray(pred), np.asarray(reference)
            with (run / "heldout_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
                for r in per:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            results[source] = {"training_answers": len(train_rows), "training_class_counts": dict(Counter(r["operation"] for r in train_rows)),
                "development_answers": len(dev_rows), "development_class_counts": dict(Counter(r["operation"] for r in dev_rows)),
                "heldout_answers": len(test_rows), "heldout_material_groups": len({r["group"] for r in test_rows}),
                "heldout_class_counts": dict(Counter(r["operation"] for r in test_rows)),
                "holdout_model_metrics": metric(y, pred, cfg["class_order"], 10),
                "original_supervised_model_metrics": metric(y, reference, cfg["class_order"], 10),
                "selected_epoch": description["selected_epoch"], "history": description["history"],
                "predictions_sha256": digest(run / "heldout_predictions.jsonl"),
                "checkpoint_sha256": digest(run / "span_mil_best.pt")}
            atomic(out / "partial_summary.json", {"status": "in_progress", "results": results})
            del model
        summary = {"status": "complete", "source_holdouts": results,
            "limitations": ["frozen anonymous structure saw discovery-set gradients from all sources, including the heldout source",
                "source holdout applies to supervised classifier training and development only; this is transductive",
                "source is confounded with task family; one-source single-class subsets do not support four-class macro claims",
                "heldout versus original classifier also differs in training size and class balance",
                "one seed, prior posthoc structure selection, and reused confirmation set; no SFT task-quality conclusion"]}
        atomic(out / "summary.json", summary)
        atomic(out / "manifest.json", {"status": "complete", "config_sha256": digest(config),
            "script_sha256": digest(Path(__file__)), "structure_summary_sha256": digest(clusters / "summary.json"),
            "selection_sha256": digest(private), "summary_sha256": digest(out / "summary.json"),
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "completed_sources": list(results), "elapsed_seconds": round(time.monotonic()-started,1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic()-started,1)})
        raise


if __name__ == "__main__":
    main()
