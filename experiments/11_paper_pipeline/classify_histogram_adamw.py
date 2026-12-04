#!/usr/bin/env python3
"""Linear histogram baseline with the same AdamW protocol as span MIL."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from classify_answer_bags import atomic, metric
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]


def predict(model, rows):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.stack([r["hist"] for r in rows]), dtype=torch.float32)
        return torch.softmax(model(x), dim=1).cpu().numpy().astype(np.float64)


def assess(model, rows, classes):
    p = predict(model, rows)
    y = np.asarray([r["y"] for r in rows], dtype=np.int64)
    result = metric(y, p, classes, 10)
    result["negative_log_likelihood"] = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean())
    return result, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-directory", required=True)
    args = ap.parse_args()
    config = ROOT / args.config
    cfg = json.loads(config.read_text(encoding="utf-8"))
    structure = ROOT / cfg["structure_directory"] / "clusters"
    baseline = ROOT / cfg["baseline_directory"]
    private = ROOT / cfg["gradient_directory"] / "plan/private_selection.jsonl"
    state = json.loads((structure / "status.json").read_text(encoding="utf-8"))
    frozen = json.loads((structure / "summary.json").read_text(encoding="utf-8"))
    old = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    predictions = baseline / "predictions.jsonl"
    if (state.get("status") != "complete" or frozen.get("status") != "anonymous_structure_frozen" or
            old.get("status") != "complete" or digest(predictions) != old["predictions_sha256"] or
            digest(private) != old["private_selection_sha256"] or
            digest(structure / "summary.json") != old["anonymous_structure_summary_sha256"]):
        raise ValueError("baseline or frozen structure provenance differs")
    original = read_jsonl(private)
    by_id = {x["anonymous_answer_id"]: x for x in original}
    old_predictions = read_jsonl(predictions)
    if len(by_id) != len(original) or len(old_predictions) != len(by_id):
        raise ValueError("answer ids missing or duplicated")
    rows, groups = [], defaultdict(set)
    for x in old_predictions:
        row = by_id.get(x["aid"])
        if (not row or row["operation"] != x["operation"] or row["partition"] != x["partition"] or
                x["operation"] not in cfg["class_order"]):
            raise ValueError("label or partition mismatch")
        h = np.asarray(x["histogram"], dtype=np.float64)
        if h.shape != (16,) or not np.isfinite(h).all() or abs(h.sum() - 1.0) > 1e-9:
            raise ValueError("missing or invalid histogram")
        groups[row["material_group_id"]].add(row["partition"])
        rows.append({"aid": x["aid"], "partition": x["partition"], "operation": x["operation"],
                     "y": cfg["class_order"].index(x["operation"]), "hist": h})
    if any(len(v) > 1 for v in groups.values()) or len({r["aid"] for r in rows}) != len(rows):
        raise ValueError("material group crosses partitions or duplicate answer")
    train = [r for r in rows if r["partition"] == cfg["training_partition"]]
    dev = [r for r in rows if r["partition"] == cfg["development_partition"]]
    if not train or not dev or set(r["y"] for r in train) != set(range(4)):
        raise ValueError("missing train/dev set or training class")
    out = ROOT / args.output_directory
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    model = nn.Linear(16, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  betas=tuple(cfg["adam_betas"]), eps=cfg["adam_epsilon"],
                                  weight_decay=cfg["weight_decay"])
    best_key, history = None, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = np.random.Generator(np.random.PCG64(cfg["seed"] + epoch)).permutation(len(train))
        total, count = 0.0, 0
        for start in range(0, len(order), cfg["batch_size_answers"]):
            batch = [train[int(j)] for j in order[start:start + cfg["batch_size_answers"]]]
            x = torch.as_tensor(np.stack([r["hist"] for r in batch]), dtype=torch.float32)
            y = torch.as_tensor([r["y"] for r in batch], dtype=torch.int64)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_l2"], error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            count += len(batch)
        report, _ = assess(model, dev, cfg["class_order"])
        key = (float(report["macro_f1"]), -float(report["negative_log_likelihood"]), -epoch)
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, out / "histogram_linear_adamw_best.pt")
        history.append({"epoch": epoch, "train_mean_cross_entropy": total / count,
                        "development_macro_f1": report["macro_f1"],
                        "development_accuracy": report["accuracy"],
                        "development_nll": report["negative_log_likelihood"]})
    best = torch.load(out / "histogram_linear_adamw_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state"])
    prob = predict(model, rows)
    with (out / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for row, p in zip(rows, prob, strict=True):
            rec = {k: row[k] for k in ("aid", "partition", "operation")}
            rec["probabilities"] = {"histogram_linear_adamw": p.tolist()}
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    outputs = {}
    for part in (cfg["training_partition"], cfg["development_partition"], cfg["confirmation_partition"]):
        subset = [r for r in rows if r["partition"] == part]
        outputs[part], _ = assess(model, subset, cfg["class_order"])
    result = {"status": "complete", "model": "histogram_linear_adamw", "parameters": 68,
              "selected_epoch": best["epoch"], "history": history, "metrics": outputs,
              "device": "cpu", "torch_version": torch.__version__,
              "limitations": ["Exploratory post-hoc ARI structure and previously viewed confirmation split.",
                              "Answer labels are weak labels; source and task confounding remains."]}
    atomic(out / "summary.json", result)
    atomic(out / "manifest.json", {"status": "complete", "config_sha256": digest(config),
        "script_sha256": digest(Path(__file__)), "private_selection_sha256": digest(private),
        "predictions_sha256": digest(out / "predictions.jsonl"), "summary_sha256": digest(out / "summary.json"),
        "baseline_manifest_sha256": digest(baseline / "manifest.json"),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - started, 1)})
    print(json.dumps({"status": "complete", "selected_epoch": best["epoch"],
                      "confirmation_accuracy": outputs[cfg["confirmation_partition"]]["accuracy"],
                      "confirmation_macro_f1": outputs[cfg["confirmation_partition"]]["macro_f1"]}), flush=True)


if __name__ == "__main__":
    main()
