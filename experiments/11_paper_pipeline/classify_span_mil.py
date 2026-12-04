#!/usr/bin/env python3
"""Exploratory answer-label MIL over frozen anonymous span-gradient structures."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from classify_answer_bags import atomic, bag_histogram, metric

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class HistogramMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.first = nn.Linear(16, hidden)
        self.last = nn.Linear(hidden, 4)

    def forward(self, h):
        return self.last(torch.tanh(self.first(h)))


class SpanMIL(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gradient = nn.Linear(8192, hidden)
        self.cluster_embedding = nn.Embedding(16, hidden)
        self.attention = nn.Linear(hidden, 4, bias=False)
        self.value = nn.Linear(hidden, 4, bias=False)
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, token, starts, ends, norms, q, log_beta):
        # Linearity lets us transform tokens before taking each span sum.
        projected_tokens = F.linear(token, self.gradient.weight, bias=None)
        prefix = torch.cat((torch.zeros((1, projected_tokens.shape[1]), dtype=torch.float64, device=token.device),
                            torch.cumsum(projected_tokens, dim=0, dtype=torch.float64)), dim=0)
        span_hidden = ((prefix[ends] - prefix[starts]).to(torch.float32) / norms[:, None])
        v = torch.tanh(span_hidden + self.gradient.bias + self.cluster_embedding(q))
        alpha = torch.softmax(self.attention(v) + log_beta[:, None], dim=0)
        value = self.value(v)
        logits = self.bias + torch.sum(alpha * value, dim=0)
        return logits, alpha, value


class FeatureReader:
    def __init__(self, capture, projection, clusters, examples):
        self.capture = capture
        self.projection = projection
        self.clusters = clusters
        self.rows = {r["aid"]: r for r in examples}
        self.cache = {}
        self.norm_cache = {}
        self.verified_projection = set()
        self.assign_hash = {r["anonymous_answer_id"]: r["sha256"]
                            for r in read_jsonl(clusters / "assignment_digests.jsonl")}
        self.projection_hash = {r["anonymous_answer_id"]: r["sha256"]
                                for r in read_jsonl(projection / "sequence_digests.jsonl")}
        if set(self.rows) != set(self.assign_hash) or set(self.rows) != set(self.projection_hash):
            raise ValueError("answer and frozen gradient/assignment manifests differ")

    def indices(self, aid):
        if aid in self.cache:
            return self.cache[aid]
        row = self.rows[aid]
        seq = self.capture / "sequences" / aid
        metadata = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
        assign = self.clusters / "anonymous_assignments" / (aid + ".npz")
        if (metadata.get("status") != "batch_reconstruction_verified" or
                digest(seq / "span_index.npz") != metadata["span_index_sha256"] or
                digest(assign) != self.assign_hash[aid]):
            raise ValueError("unverified or changed span indices or cluster assignment")
        with np.load(seq / "span_index.npz", allow_pickle=False) as t, np.load(assign, allow_pickle=False) as a:
            starts, ends, q = t["start"].astype(np.int64), t["end"].astype(np.int64), a["cluster_id"].astype(np.int64)
        length = row["length"]
        expected = [(s, s + w) for w in range(5, min(15, length) + 1) for s in range(length - w + 1)]
        if (len(expected) != len(starts) or len(starts) != len(ends) or len(ends) != len(q) or
                any((int(s), int(e)) != pair for s, e, pair in zip(starts, ends, expected, strict=True)) or
                np.any((q < -1) | (q >= 16))):
            raise ValueError("candidate enumeration or cluster id differs")
        existing_hist = bag_histogram(starts, ends, q, 16)
        if existing_hist is None:
            self.cache[aid] = None
            return None
        if not np.allclose(existing_hist, row["hist"], atol=1e-10, rtol=0):
            raise ValueError("computed histogram differs from the frozen baseline")
        valid = np.flatnonzero((q >= 0) & (q < 16))
        widths = ends[valid] - starts[valid]
        unique, counts = np.unique(widths, return_counts=True)
        count_for_width = dict(zip(unique.tolist(), counts.tolist(), strict=True))
        beta = np.asarray([1.0 / (len(unique) * count_for_width[int(w)]) for w in widths], dtype=np.float64)
        if not np.isclose(beta.sum(), 1.0, atol=1e-12):
            raise ValueError("length-balanced prior does not sum to one")
        self.cache[aid] = (starts[valid], ends[valid], q[valid], np.log(beta), valid)
        return self.cache[aid]

    def tensors(self, aid, device):
        index = self.indices(aid)
        if index is None:
            return None
        starts, ends, q, log_beta, valid = index
        path = self.projection / "sequences" / (aid + ".npy")
        if aid not in self.verified_projection:
            if digest(path) != self.projection_hash[aid]:
                raise ValueError("projected token gradients changed")
            self.verified_projection.add(aid)
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.shape != (self.rows[aid]["length"], 8192) or arr.dtype != np.float32:
            raise ValueError("projected token gradient shape/dtype mismatch")
        token = torch.as_tensor(np.array(arr, copy=True), device=device)
        s = torch.as_tensor(starts, dtype=torch.int64, device=device)
        e = torch.as_tensor(ends, dtype=torch.int64, device=device)
        if aid not in self.norm_cache:
            # Match the frozen structure's float64 prefix accumulation and float32 span vectors.
            prefix = torch.cat((torch.zeros((1, 8192), dtype=torch.float64, device=device),
                                torch.cumsum(token, dim=0, dtype=torch.float64)), dim=0)
            span = (prefix[e] - prefix[s]).to(torch.float32)
            norms = torch.linalg.vector_norm(span, dim=1)
            if not bool(torch.isfinite(span).all()) or not bool(torch.isfinite(norms).all()) or bool((norms <= 0).any()):
                raise ValueError("frozen valid span has zero or non-finite projected gradient")
            self.norm_cache[aid] = norms.cpu().numpy()
        return (token, s, e, torch.as_tensor(self.norm_cache[aid], dtype=torch.float32, device=device),
                torch.as_tensor(q, dtype=torch.int64, device=device),
                torch.as_tensor(log_beta, dtype=torch.float32, device=device), valid)


def nll(y, probs):
    return float(-np.log(np.maximum(probs[np.arange(len(y)), y], 1e-300)).mean())


def model_output(model, name, row, reader, device):
    if name == "histogram_mlp":
        h = torch.as_tensor(row["hist"], dtype=torch.float32, device=device)
        return model(h), None
    loaded = reader.tensors(row["aid"], device)
    if loaded is None:
        return None, None
    token, starts, ends, norms, q, log_beta, valid = loaded
    logits, alpha, value = model(token, starts, ends, norms, q, log_beta)
    return logits, (alpha, value, valid)


def evaluate(model, name, rows, reader, device, classes):
    model.eval()
    probabilities, labels, kept = [], [], []
    with torch.no_grad():
        for row in rows:
            logits, _ = model_output(model, name, row, reader, device)
            if logits is None:
                continue
            probabilities.append(torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64))
            labels.append(row["y"])
            kept.append(row)
    if not labels:
        raise ValueError("no valid answers for evaluation")
    y, p = np.asarray(labels, dtype=np.int64), np.stack(probabilities)
    report = metric(y, p, classes, 10)
    report["negative_log_likelihood"] = nll(y, p)
    report["missing_answers"] = len(rows) - len(kept)
    return report


def train(name, model, train_rows, dev_rows, reader, cfg, out, status, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  betas=tuple(cfg["adam_betas"]), eps=cfg["adam_epsilon"],
                                  weight_decay=cfg["weight_decay"])
    best_key, history = None, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = np.random.Generator(np.random.PCG64(cfg["seed"] + epoch)).permutation(len(train_rows))
        total_loss, seen = 0.0, 0
        for start in range(0, len(order), cfg["batch_size_answers"]):
            if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                raise RuntimeError("disk reserve reached")
            indexes = order[start:start + cfg["batch_size_answers"]]
            optimizer.zero_grad(set_to_none=True)
            for idx in indexes:
                row = train_rows[int(idx)]
                logits, _ = model_output(model, name, row, reader, device)
                if logits is None:
                    raise ValueError("invalid training answer after eligibility freeze")
                target = torch.tensor([row["y"]], dtype=torch.int64, device=device)
                loss = F.cross_entropy(logits[None, :], target)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("non-finite supervised loss")
                total_loss += float(loss.detach())
                seen += 1
                (loss / len(indexes)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_l2"], error_if_nonfinite=True)
            optimizer.step()
            if seen % 100 == 0 or seen == len(train_rows):
                atomic(status, {"status": "training", "model": name, "epoch": epoch,
                                "answers_this_epoch": seen, "training_answers": len(train_rows),
                                "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3)})
        dev = evaluate(model, name, dev_rows, reader, device, cfg["class_order"])
        if dev["macro_f1"] is None or dev["missing_answers"]:
            raise ValueError("development set is incomplete")
        candidate_key = (float(dev["macro_f1"]), -float(dev["negative_log_likelihood"]), -epoch)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, out / (name + "_best.pt"))
        record = {"epoch": epoch, "train_mean_cross_entropy": total_loss / seen,
                  "development_macro_f1": dev["macro_f1"], "development_accuracy": dev["accuracy"],
                  "development_nll": dev["negative_log_likelihood"], "selected_so_far": candidate_key == best_key}
        history.append(record)
        print("EPOCH", name, json.dumps(record), flush=True)
    checkpoint = torch.load(out / (name + "_best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return {"selected_epoch": checkpoint["epoch"], "history": history,
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    capture = ROOT / cfg["gradient_directory"] / cfg["capture_name"]
    projection = ROOT / cfg["structure_directory"] / "projection"
    clusters = ROOT / cfg["structure_directory"] / "clusters"
    baseline = ROOT / cfg["baseline_directory"]
    private = ROOT / cfg["gradient_directory"] / "plan/private_selection.jsonl"
    summary = json.loads((clusters / "summary.json").read_text(encoding="utf-8"))
    state = json.loads((clusters / "status.json").read_text(encoding="utf-8"))
    proj_manifest = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    base_manifest = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    capture_status = json.loads((capture / "status.json").read_text(encoding="utf-8"))
    center = clusters / f"centers_k{summary['selected_k']:02d}_seed{summary['selected_seed']}.npy"
    if (state.get("status") != "complete" or summary.get("status") != "anonymous_structure_frozen" or
            summary.get("selected_k") != 16 or capture_status.get("status") != "complete" or
            proj_manifest.get("dimension") != 8192 or digest(center) != summary["selected_centers_sha256"] or
            digest(clusters / "model_selection.json") != summary["model_selection_sha256"] or
            digest(clusters / "assignment_digests.jsonl") != summary["assignment_digests_sha256"] or
            digest(projection / "manifest.json") != summary["projection_manifest_sha256"] or
            digest(projection / "sequence_digests.jsonl") != proj_manifest["sequence_digests_sha256"] or
            digest(capture / "anonymous_answers.jsonl") != summary["anonymous_answers_sha256"] or
            digest(baseline / "predictions.jsonl") != base_manifest["predictions_sha256"] or
            digest(private) != base_manifest["private_selection_sha256"]):
        raise ValueError("frozen artifacts or provenance do not match")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    if cfg["gpu_max_memory_fraction"] > 0.30 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource limits outside configuration contract")
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
    torch.set_num_threads(2)
    device = torch.device("cuda")
    bags = read_jsonl(capture / "anonymous_answers.jsonl")
    # Labels and baseline histograms are opened only after the structure checks above.
    labels = read_jsonl(private)
    label_by_id = {r["anonymous_answer_id"]: r for r in labels}
    baseline_predictions = read_jsonl(baseline / "predictions.jsonl")
    base_by_id = {r["aid"]: r for r in baseline_predictions}
    if (len(label_by_id) != len(labels) or len(base_by_id) != len(baseline_predictions) or
            {r["anonymous_answer_id"] for r in bags} != set(label_by_id) or set(label_by_id) != set(base_by_id)):
        raise ValueError("answer ids mismatch")
    groups, examples = defaultdict(set), []
    for bag in bags:
        aid = bag["anonymous_answer_id"]
        row, prior = label_by_id[aid], base_by_id[aid]
        if (row["operation"] not in cfg["class_order"] or row["partition"] != bag["partition"] or
                prior["partition"] != bag["partition"] or prior["operation"] != row["operation"]):
            raise ValueError("label or partition mismatch")
        hist = prior["histogram"]
        if hist is None or len(hist) != 16 or not np.isfinite(hist).all() or abs(sum(hist) - 1.0) > 1e-9:
            raise ValueError("missing or invalid baseline histogram")
        groups[row["material_group_id"]].add(row["partition"])
        examples.append({"aid": aid, "group": row["material_group_id"], "partition": row["partition"],
                         "operation": row["operation"], "y": cfg["class_order"].index(row["operation"]),
                         "hist": np.asarray(hist, dtype=np.float64), "length": bag["answer_length"]})
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError("material group crosses partitions")
    train_rows = [r for r in examples if r["partition"] == cfg["training_partition"]]
    dev_rows = [r for r in examples if r["partition"] == cfg["development_partition"]]
    if not train_rows or not dev_rows or set(r["y"] for r in train_rows) != set(range(4)):
        raise ValueError("empty split or missing training class")
    out = ROOT / cfg["output_directory"]
    if shutil.disk_usage(out.parent).free < cfg["disk_min_remaining_gib"] * 1024**3:
        raise RuntimeError("insufficient disk reserve")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    reader = FeatureReader(capture, projection, clusters, examples)
    try:
        models, descriptions = {}, {}
        for name, constructor in (("histogram_mlp", HistogramMLP), ("span_mil", SpanMIL)):
            torch.manual_seed(cfg["seed"])
            torch.cuda.manual_seed_all(cfg["seed"])
            model = constructor(cfg["hidden_dimensions"]).to(device)
            descriptions[name] = train(name, model, train_rows, dev_rows, reader, cfg, out, status, device)
            models[name] = model
        (out / "span_attention").mkdir()
        predictions = out / "predictions.jsonl"
        predicted = {name: {} for name in models}
        with predictions.open("x", encoding="utf-8", newline="\n") as f, torch.no_grad():
            for j, row in enumerate(examples):
                probabilities = {}
                for name, model in models.items():
                    logits, detail = model_output(model, name, row, reader, device)
                    if logits is None:
                        raise ValueError("unexpected missing feature during prediction")
                    probabilities[name] = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64).tolist()
                    predicted[name][row["aid"]] = probabilities[name]
                    if name == "span_mil":
                        alpha, value, valid = detail
                        np.savez_compressed(out / "span_attention" / (row["aid"] + ".npz"),
                            valid_candidate_indices=valid, class_attention=alpha.cpu().numpy(),
                            class_values=value.cpu().numpy())
                rec = {k: row[k] for k in ("aid", "group", "partition", "operation", "length")}
                rec["probabilities"] = probabilities
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if (j + 1) % 100 == 0:
                    atomic(status, {"status": "writing_predictions", "answers": j + 1, "total": len(examples)})
        outputs = {}
        for name, model in models.items():
            outputs[name] = {}
            for partition in (cfg["training_partition"], cfg["development_partition"], cfg["confirmation_partition"]):
                rows = [r for r in examples if r["partition"] == partition]
                y = np.asarray([r["y"] for r in rows], dtype=np.int64)
                p = np.asarray([predicted[name][r["aid"]] for r in rows], dtype=np.float64)
                report = metric(y, p, cfg["class_order"], 10)
                report["negative_log_likelihood"] = nll(y, p)
                report["missing_answers"] = 0
                outputs[name][partition] = report
        result = {"status": "complete", "models": descriptions, "metrics": outputs,
                  "partition_counts": {p: sum(r["partition"] == p for r in examples) for p in
                                       (cfg["training_partition"], cfg["development_partition"], cfg["confirmation_partition"])},
                  "limitations": ["Exploratory post-hoc ARI structure and previously viewed confirmation split.",
                    "Answer labels are weak bag labels, not span-level truth.",
                    "Attention is an internal pooling coefficient, not a causal explanation or final span selection.",
                    "Source, task, format and language are confounded; source breakdown is descriptive.",
                    "No SFT parameter intervention or task-quality comparison is performed."]}
        atomic(out / "summary.json", result)
        atomic(out / "manifest.json", {"status": "complete", "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)), "private_selection_sha256": digest(private),
            "predictions_sha256": digest(predictions), "summary_sha256": digest(out / "summary.json"),
            "structure_summary_sha256": digest(clusters / "summary.json"),
            "projection_manifest_sha256": digest(projection / "manifest.json"),
            "baseline_manifest_sha256": digest(baseline / "manifest.json"),
            "torch_version": torch.__version__, "numpy_version": np.__version__,
            "gpu": torch.cuda.get_device_name(), "elapsed_seconds": round(time.monotonic() - started, 1),
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "answers": len(examples),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
