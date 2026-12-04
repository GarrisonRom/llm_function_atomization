#!/usr/bin/env python3
"""Audit and project anonymous token gradients without reading operation labels."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def keyhash(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def build_map(coords, dimension, seed):
    p = coords["selected_count"]
    bucket = np.empty(p, dtype=np.int64)
    sign = np.empty(p, dtype=np.float32)
    assigned = np.zeros(p, dtype=np.bool_)
    for record in coords["coordinates"]:
        name, start, end = record["name"], record["start"], record["end"]
        if start < 0 or end > p or start >= end or assigned[start:end].any():
            raise ValueError("invalid coordinate range")
        for j in range(end - start):
            h = hashlib.sha256(f"{seed}|{name}|{j}".encode("utf-8")).digest()
            bucket[start + j] = int.from_bytes(h[:8], "big") % dimension
            sign[start + j] = 1.0 if (h[8] & 1) == 0 else -1.0
        assigned[start:end] = True
    if not assigned.all():
        raise ValueError("incomplete coordinate map")
    return bucket, sign


def project_gpu(x, bucket, sign, d):
    indexes = torch.as_tensor(bucket, dtype=torch.long, device="cuda")
    signs = torch.as_tensor(sign, dtype=torch.float32, device="cuda")
    out = torch.zeros((x.shape[0], d), dtype=torch.float32, device="cuda")
    out.scatter_add_(1, indexes.unsqueeze(0).expand(x.shape[0], -1), x * signs.unsqueeze(0))
    return out


def raw_vector(raw, entry, p):
    path = raw / "sequences" / entry["answer"] / "token_gradients.npy"
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.ndim != 2 or a.shape[1] != p or entry["end"] > a.shape[0] - 1:
        raise ValueError("raw span index out of bounds")
    g = np.sum(a[entry["start"]:entry["end"]], axis=0, dtype=np.float32)
    if not np.isfinite(g).all():
        raise ValueError("nonfinite raw span")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    capture = ROOT / cfg["gradient_output_directory"] / cfg["capture_name"]
    coordinate_path = ROOT / cfg["sft_directory"] / "parameter_coordinates.json"
    state = json.loads((capture / "status.json").read_text(encoding="utf-8"))
    provenance = json.loads((capture / "provenance.json").read_text(encoding="utf-8"))
    if state.get("status") != "complete":
        raise ValueError("complete validated capture is required")
    if (digest(capture / "anonymous_answers.jsonl") != state["anonymous_answers_sha256"] or
            digest(coordinate_path) != provenance["coordinate_sha256"]):
        raise ValueError("anonymous inputs or coordinate hash changed")
    if cfg["gpu_max_memory_fraction"] > 0.4 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource settings exceed contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU memory")
    out = ROOT / cfg["output_directory"] / "projection"
    out.mkdir(parents=True, exist_ok=False)
    status_path = out / "status.json"
    started = time.monotonic()
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        coords = json.loads(coordinate_path.read_text(encoding="utf-8"))
        bags = [json.loads(line) for line in (capture / "anonymous_answers.jsonl").open(encoding="utf-8")]
        allowed = {"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"}
        if any(set(b) != allowed for b in bags) or len(bags) != state["completed_sequences"]:
            raise ValueError("anonymous metadata fields/count mismatch")
        if len({b["anonymous_answer_id"] for b in bags}) != len(bags):
            raise ValueError("repeated anonymous answer id")
        ref_best, query_best = {}, {}
        atomic(status_path, {"status": "selecting_anonymous_reference_windows"})
        for n, bag in enumerate(bags):
            if bag["partition"] != "gradient_discovery":
                continue
            seq = capture / "sequences" / bag["anonymous_answer_id"]
            meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
            if meta["status"] != "batch_reconstruction_verified" or digest(seq / "span_index.npz") != meta["span_index_sha256"]:
                raise ValueError("sequence not verified or span index changed")
            with np.load(seq / "span_index.npz", allow_pickle=False) as z:
                starts, ends = z["start"], z["end"]
            if len(starts) != meta["span_count"]:
                raise ValueError("span count differs")
            group, answer = bag["anonymous_group_id"], bag["anonymous_answer_id"]
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
                for label, best in (("reference", ref_best), ("query", query_best)):
                    h = keyhash(cfg["seed"], label, group, answer, s, e)
                    candidate = {"group": group, "answer": answer, "start": s, "end": e, "hash": h}
                    if group not in best or (h, answer, s, e) < (best[group]["hash"], best[group]["answer"],
                                                               best[group]["start"], best[group]["end"]):
                        best[group] = candidate
            if n % 100 == 0:
                atomic(status_path, {"status": "selecting_anonymous_reference_windows", "answers_scanned": n + 1,
                                     "elapsed_seconds": round(time.monotonic() - started, 1)})
        refs, qs, skipped = [], [], Counter()
        for entry in sorted(ref_best.values(), key=lambda x: (x["hash"], x["answer"], x["start"], x["end"])):
            if len(refs) >= cfg["projection_reference_groups"]:
                break
            vector = raw_vector(capture, entry, coords["selected_count"])
            if not np.any(vector):
                skipped["reference_zero_raw_span_group"] += 1
                continue
            refs.append((entry, vector))
        ref_groups = {item[0]["group"] for item in refs}
        for entry in sorted(query_best.values(), key=lambda x: (x["hash"], x["answer"], x["start"], x["end"])):
            if entry["group"] in ref_groups:
                continue
            if len(qs) >= cfg["projection_query_groups"]:
                break
            vector = raw_vector(capture, entry, coords["selected_count"])
            if not np.any(vector):
                skipped["query_zero_raw_span_group"] += 1
                continue
            qs.append((entry, vector))
        if len(refs) < cfg["projection_minimum_reference_groups"] or len(qs) < cfg["projection_minimum_query_groups"]:
            raise RuntimeError("too few nonzero distinct reference/query groups")
        refs.sort(key=lambda x: (x[0]["answer"], x[0]["start"], x[0]["end"]))
        qmat = torch.tensor(np.stack([v for _, v in qs]), device="cuda")
        rmat = torch.tensor(np.stack([v for _, v in refs]), device="cuda")
        qnorm = torch.linalg.vector_norm(qmat, dim=1, keepdim=True)
        rnorm = torch.linalg.vector_norm(rmat, dim=1, keepdim=True)
        if bool((qnorm == 0).any() or (rnorm == 0).any()):
            raise ValueError("zero raw vector escaped prefilter")
        raw_cos = ((qmat / qnorm) @ (rmat / rnorm).T).cpu().numpy()
        raw_order = np.argsort(-raw_cos, axis=1, kind="stable")[:, :cfg["projection_topk"]]
        trials, chosen, chosen_map = [], None, None
        for dim in cfg["projection_dimensions"]:
            atomic(status_path, {"status": "auditing_projection", "dimension": dim,
                                 "elapsed_seconds": round(time.monotonic() - started, 1)})
            bucket, sign = build_map(coords, dim, cfg["seed"])
            qp, rp = project_gpu(qmat, bucket, sign, dim), project_gpu(rmat, bucket, sign, dim)
            qn, rn = torch.linalg.vector_norm(qp, dim=1, keepdim=True), torch.linalg.vector_norm(rp, dim=1, keepdim=True)
            zero_query, zero_ref = int((qn == 0).sum()), int((rn == 0).sum())
            if zero_query or zero_ref:
                trials.append({"dimension": dim, "status": "zero_projected_audit_vector",
                               "zero_query": zero_query, "zero_reference": zero_ref})
                continue
            cos = ((qp / qn) @ (rp / rn).T).cpu().numpy()
            errors = np.sort(np.abs(raw_cos - cos).ravel())
            p95 = float(errors[math.ceil(.95 * len(errors)) - 1])
            projected_order = np.argsort(-cos, axis=1, kind="stable")[:, :cfg["projection_topk"]]
            recall = float(np.mean([len(set(a) & set(b)) / cfg["projection_topk"]
                                    for a, b in zip(raw_order, projected_order, strict=True)]))
            passed = p95 <= cfg["projection_maximum_absolute_cosine_error_p95"] and recall >= cfg["projection_minimum_mean_recall"]
            trials.append({"dimension": dim, "absolute_cosine_error_p95": p95,
                           "mean_topk_recall": recall, "passed": passed})
            if passed:
                chosen, chosen_map = dim, (bucket, sign)
                break
        atomic(out / "projection_audit.json", {"status": "passed" if chosen else "failed",
            "trials": trials, "selected_dimension": chosen,
            "reference_count": len(refs), "query_count": len(qs), "skipped": dict(skipped),
            "references": [e for e, _ in refs], "queries": [e for e, _ in qs]})
        if chosen is None:
            raise RuntimeError("all label-free projection settings failed the predeclared audit")
        del qmat, rmat, qp, rp
        torch.cuda.empty_cache()
        bucket, sign = chosen_map
        np.savez_compressed(out / "countsketch_map.npz", bucket=bucket, sign=sign)
        total_answer_tokens = sum(b["answer_length"] for b in bags)
        expected = total_answer_tokens * chosen * 4
        if shutil.disk_usage(out).free < expected + cfg["disk_min_remaining_gib"] * 1024**3:
            raise RuntimeError("insufficient disk for complete token projections plus reserve")
        (out / "sequences").mkdir()
        projection_digests = []
        audit_ids = {b["anonymous_answer_id"] for b in sorted(
            bags, key=lambda x: keyhash(cfg["seed"], "linearity", x["anonymous_answer_id"]))[:cfg["projection_linearity_checks"]]}
        max_error, tested = 0.0, 0
        for n, bag in enumerate(bags):
            seq = capture / "sequences" / bag["anonymous_answer_id"]
            meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
            raw_path = seq / "token_gradients.npy"
            if meta["status"] != "batch_reconstruction_verified" or digest(raw_path) != meta["gradient_sha256"]:
                raise ValueError("raw gradient failed provenance check")
            arr = np.load(raw_path, mmap_mode="r", allow_pickle=False)
            length = bag["answer_length"]
            if arr.shape != (length + 1, coords["selected_count"]):
                raise ValueError("gradient shape mismatch")
            t = torch.tensor(np.array(arr[:length], copy=True), device="cuda")
            projections = project_gpu(t, bucket, sign, chosen).cpu().numpy()
            if not np.isfinite(projections).all():
                raise ValueError("nonfinite token projection")
            if bag["anonymous_answer_id"] in audit_ids:
                with np.load(seq / "span_index.npz", allow_pickle=False) as z:
                    s, e = int(z["start"][0]), int(z["end"][0])
                g = np.sum(arr[s:e], axis=0, dtype=np.float32)
                direct = np.zeros(chosen, dtype=np.float32)
                np.add.at(direct, bucket, g * sign)
                token_sum = np.sum(projections[s:e], axis=0, dtype=np.float32)
                err = float(np.linalg.norm(direct - token_sum) / max(float(np.linalg.norm(direct)), 1e-12))
                if not math.isfinite(err) or err > cfg["projection_linearity_max_relative_error"]:
                    raise RuntimeError("projection linearity check failed: " + str(err))
                max_error, tested = max(max_error, err), tested + 1
            target = out / "sequences" / (bag["anonymous_answer_id"] + ".npy")
            temp = target.with_name(target.name + ".partial")
            with temp.open("xb") as f:
                np.save(f, projections)
            os.replace(temp, target)
            projection_digests.append({"anonymous_answer_id": bag["anonymous_answer_id"],
                                       "sha256": digest(target)})
            del t, projections
            if n % 20 == 0:
                atomic(status_path, {"status": "projecting_anonymous_answers", "completed_answers": n + 1,
                    "total_answers": len(bags), "dimension": chosen, "linearity_checks": tested,
                    "disk_free_gib": round(shutil.disk_usage(out).free / 1024**3, 1),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                    "updated_utc": datetime.now(timezone.utc).isoformat()})
        digest_path = out / "sequence_digests.jsonl"
        with digest_path.open("x", encoding="utf-8", newline="\n") as f:
            for item in projection_digests:
                f.write(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n")
        atomic(out / "manifest.json", {"status": "anonymous_projection_complete_not_clustered", "dimension": chosen,
            "answer_count": len(bags), "answer_tokens": total_answer_tokens, "linearity_checks": tested,
            "max_linearity_relative_error": max_error, "projection_audit_sha256": digest(out / "projection_audit.json"),
            "countsketch_map_sha256": digest(out / "countsketch_map.npz"),
            "sequence_digests_sha256": digest(digest_path),
            "anonymous_answers_sha256": digest(capture / "anonymous_answers.jsonl"),
            "coordinate_sha256": digest(coordinate_path), "capture_provenance_sha256": digest(capture / "provenance.json"),
            "script_sha256": digest(Path(__file__)), "config_sha256": digest(config_path),
            "label_visibility": cfg["label_visibility"]})
        atomic(status_path, {"status": "complete", "dimension": chosen, "answers": len(bags),
                             "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status_path, {"status": "failed_or_interrupted", "error": str(exc),
               "traceback": traceback.format_exc(), "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
