#!/usr/bin/env python3
"""Frozen span-MIL input ablation, rebuilding span norms and anonymous assignments."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from classify_answer_bags import atomic, group_bootstrap, metric
from classify_span_mil import SpanMIL, digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]


def coordinate_masks(coords, seeds):
    p = coords["selected_count"]
    blocks = defaultdict(list)
    names, offsets = [None] * p, np.zeros(p, dtype=np.int64)
    for c in coords["coordinates"]:
        a, b = c["start"], c["end"]
        if a < 0 or b > p or a >= b or any(x is not None for x in names[a:b]):
            raise ValueError("invalid coordinate map")
        for k in range(a, b):
            names[k], offsets[k] = c["name"], k - a
        for key in (f"layer_{c['layer']}", f"module_{c['module']}", f"factor_{c['factor']}"):
            blocks[key].extend(range(a, b))
    if any(n is None for n in names):
        raise ValueError("incomplete coordinate map")
    result, info = {}, {}
    for name in sorted(blocks):
        indexes = np.asarray(sorted(blocks[name]), dtype=np.int64)
        result[name] = indexes
        info[name] = {"kind": "parameter_block", "size": len(indexes)}
        for seed in seeds:
            name2 = f"{name}__random_{seed}"
            # Sampling over all P coordinates permits a size match even for blocks > P/2.
            rank = lambda j: (hashlib.sha256(f"{seed}|{name}|{names[j]}|{offsets[j]}".encode()).digest(), j)
            chosen = np.asarray(sorted(sorted(range(p), key=rank)[:len(indexes)]), dtype=np.int64)
            result[name2] = chosen
            info[name2] = {"kind": "random_size_matched", "parent": name, "seed": seed,
                           "size": len(chosen), "overlap_with_parent": int(np.intersect1d(indexes, chosen).size),
                           "sampling_frame": "all recorded coordinates including the parent block"}
    return result, info


def apply_model(model, token, starts, ends, centers, batch):
    """Reassign all candidate spans using frozen centers after masking."""
    d = token.shape[1]
    prefix = torch.cat((torch.zeros((1, d), dtype=torch.float64, device=token.device),
                        torch.cumsum(token, dim=0, dtype=torch.float64)), dim=0)
    valid_s, valid_e, valid_q, valid_norm = [], [], [], []
    for a in range(0, len(starts), batch):
        s, e = starts[a:a + batch], ends[a:a + batch]
        v = (prefix[e] - prefix[s]).float()
        norms = torch.linalg.vector_norm(v, dim=1)
        good = torch.isfinite(norms) & (norms > 0) & torch.isfinite(v).all(dim=1)
        if bool(good.any()):
            n = norms[good]
            # argmax chooses the lowest index on a tie.
            q = torch.argmax((v[good] / n[:, None]) @ centers.T, dim=1)
            valid_s.append(s[good]); valid_e.append(e[good])
            valid_q.append(q); valid_norm.append(n)
    if not valid_s:
        return None
    s, e, q, norms = map(torch.cat, (valid_s, valid_e, valid_q, valid_norm))
    widths = e - s
    counts = torch.bincount(widths - 5, minlength=11)
    types = (counts > 0).sum()
    beta = 1.0 / (types * counts[widths - 5].float())
    logits, _, _ = model(token, s, e, norms, q, torch.log(beta))
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("nonfinite model output")
    return torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64), q.cpu().numpy(), int(s.numel())


def source_name(private):
    for key in ("source_dataset", "source", "task_family"):
        value = private.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, dict):
            return value.get("dataset_id") or value.get("name") or "missing"
    return "missing"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg_path = ROOT / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = ROOT / cfg["experiment_root"]
    cap = base / "gradient_capture" / cfg["capture_name"]
    structure = base / cfg["structure_name"]
    proj, cluster = structure / "projection", structure / "clusters"
    mil = base / cfg["classifier_name"]
    co_path = base / "sft/parameter_coordinates.json"
    private = base / "gradient_capture/plan/private_selection.jsonl"
    cm = json.loads((mil / "manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((cluster / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((proj / "manifest.json").read_text(encoding="utf-8"))
    cap_status = json.loads((cap / "status.json").read_text(encoding="utf-8"))
    cap_prov = json.loads((cap / "provenance.json").read_text(encoding="utf-8"))
    center_path = cluster / f"centers_k{sm['selected_k']:02d}_seed{sm['selected_seed']}.npy"
    if not (cm["status"] == "complete" and sm["status"] == "anonymous_structure_frozen"
            and cap_status["status"] == "complete" and sm["selected_k"] == 16 and pm["dimension"] == 8192):
        raise ValueError("required frozen artifacts are not complete")
    checks = [(mil / "predictions.jsonl", cm["predictions_sha256"]),
              (cluster / "summary.json", cm["structure_summary_sha256"]),
              (proj / "manifest.json", cm["projection_manifest_sha256"]),
              (center_path, sm["selected_centers_sha256"]),
              (proj / "countsketch_map.npz", pm["countsketch_map_sha256"]),
              (proj / "sequence_digests.jsonl", pm["sequence_digests_sha256"]),
              (cluster / "assignment_digests.jsonl", sm["assignment_digests_sha256"]),
              (co_path, pm["coordinate_sha256"]), (private, cm["private_selection_sha256"]),
              (cap / "anonymous_answers.jsonl", sm["anonymous_answers_sha256"])]
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError("frozen digest mismatch: " + str(path))
    if cap_prov["coordinate_sha256"] != digest(co_path) or cap_prov["selection_sha256"] != digest(private):
        raise ValueError("capture coordinate or selection provenance mismatch")
    if cfg["gpu_max_memory_fraction"] > .30 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource settings exceed agreed cap")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = ROOT / cfg["output_directory"]
    if shutil.disk_usage(out.parent).free < cfg["disk_min_remaining_gib"] * 1024**3:
        raise RuntimeError("insufficient disk reserve")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        coord = json.loads(co_path.read_text(encoding="utf-8"))
        masks, info = coordinate_masks(coord, cfg["random_seeds"])
        np.savez_compressed(out / "coordinate_masks.npz", **masks)
        atomic(out / "masks.json", info)
        with np.load(proj / "countsketch_map.npz", allow_pickle=False) as mp:
            bucket = torch.tensor(mp["bucket"], dtype=torch.int64, device="cuda")
            sign = torch.tensor(mp["sign"], dtype=torch.float32, device="cuda")
        centers = torch.tensor(np.load(center_path, allow_pickle=False), device="cuda")
        model_path = mil / "span_mil_best.pt"
        model = SpanMIL(32).cuda()
        checkpoint = torch.load(model_path, map_location="cuda", weights_only=True)
        model.load_state_dict(checkpoint["model_state"]); model.eval()
        all_bags = {r["anonymous_answer_id"]: r for r in read_jsonl(cap / "anonymous_answers.jsonl")}
        labels = {r["anonymous_answer_id"]: r for r in read_jsonl(private)}
        ph = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(proj / "sequence_digests.jsonl")}
        ah = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(cluster / "assignment_digests.jsonl")}
        predictions = [r for r in read_jsonl(mil / "predictions.jsonl") if r["partition"] == cfg["partition"]]
        predictions.sort(key=lambda r: r["aid"])
        if not predictions or len({r["aid"] for r in predictions}) != len(predictions):
            raise ValueError("empty or duplicated prediction set")
        classes = cfg["class_order"]
        provenance = {"status": "running", "config_sha256": digest(cfg_path), "script_sha256": digest(Path(__file__)),
            "classifier_checkpoint_sha256": digest(model_path), "classifier_epoch": checkpoint["epoch"],
            "classifier_manifest_sha256": digest(mil / "manifest.json"),
            "capture_provenance_sha256": digest(cap / "provenance.json"),
            "coordinate_sha256": digest(co_path), "structure_summary_sha256": digest(cluster / "summary.json"),
            "projection_manifest_sha256": digest(proj / "manifest.json"),
            "masks_sha256": digest(out / "coordinate_masks.npz"), "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "partition": cfg["partition"],
            "scope": "exploratory frozen classifier input ablation; no parameter update or task performance evaluation",
            "random_masks": "size-matched global coordinates, may overlap parent; masks.json records overlap"}
        atomic(out / "provenance.json", provenance)
        mask_tensors = {k: torch.as_tensor(v, dtype=torch.long, device="cuda") for k, v in masks.items()}
        max_prob_err, max_assign_diff = 0.0, 0
        records = []
        with (out / "per_answer.jsonl").open("x", encoding="utf-8", newline="\n") as f, torch.no_grad():
            for j, row in enumerate(predictions):
                if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                    raise RuntimeError("disk reserve reached")
                aid, y = row["aid"], classes.index(row["operation"])
                bag, label = all_bags[aid], labels[aid]
                if label["operation"] != row["operation"] or label["partition"] != row["partition"]:
                    raise ValueError("answer metadata mismatch")
                seq = cap / "sequences" / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                raw_path, ip = seq / "token_gradients.npy", seq / "span_index.npz"
                pp, ap = proj / "sequences" / (aid + ".npy"), cluster / "anonymous_assignments" / (aid + ".npz")
                if meta["status"] != "batch_reconstruction_verified" or any((
                    digest(raw_path) != meta["gradient_sha256"], digest(ip) != meta["span_index_sha256"],
                    digest(pp) != ph[aid], digest(ap) != ah[aid])):
                    raise ValueError("changed sequence artifact " + aid)
                length = bag["answer_length"]
                raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
                projected = np.load(pp, mmap_mode="r", allow_pickle=False)
                if raw.shape != (length + 1, coord["selected_count"]) or projected.shape != (length, 8192):
                    raise ValueError("sequence shape mismatch")
                with np.load(ip, allow_pickle=False) as z, np.load(ap, allow_pickle=False) as zq:
                    ss, ee, oldq = z["start"].astype(np.int64), z["end"].astype(np.int64), zq["cluster_id"].astype(np.int64)
                expected = [(s, s + w) for w in range(5, min(15, length) + 1) for s in range(length - w + 1)]
                if len(ss) != len(expected) or not all((int(s), int(e)) == pair for s, e, pair in zip(ss, ee, expected, strict=True)):
                    raise ValueError("window enumeration mismatch")
                x = torch.tensor(np.array(raw[:length], copy=True), dtype=torch.float32, device="cuda")
                original = torch.tensor(np.array(projected, copy=True), dtype=torch.float32, device="cuda")
                starts = torch.as_tensor(ss, device="cuda"); ends = torch.as_tensor(ee, device="cuda")
                base_result = apply_model(model, original, starts, ends, centers, cfg["window_batch_size"])
                if base_result is None:
                    raise ValueError("original answer is not classifiable")
                baseline, q0, valid = base_result
                saved = np.asarray(row["probabilities"]["span_mil"], dtype=np.float64)
                err = float(np.max(np.abs(baseline - saved)))
                max_prob_err = max(max_prob_err, err)
                diff = int(np.count_nonzero(q0 != oldq)) if len(q0) == len(oldq) else -1
                max_assign_diff = max(max_assign_diff, abs(diff))
                if err > cfg["baseline_probability_tolerance"] or diff != 0:
                    raise ValueError(f"original reconstruction mismatch {aid}: probability={err}, assignments={diff}")
                rec = {"aid": aid, "group": row["group"], "operation": row["operation"],
                       "source": source_name(label), "task_family": label.get("task_family", "missing"),
                       "length": length, "baseline": baseline.tolist(), "candidate_spans": len(ss), "masks": {}}
                for name, ids in mask_tensors.items():
                    block = torch.zeros_like(original)
                    block.scatter_add_(1, bucket[ids][None, :].expand(length, -1), x[:, ids] * sign[ids][None, :])
                    modified = original - block
                    result = apply_model(model, modified, starts, ends, centers, cfg["window_batch_size"])
                    if result is None:
                        rec["masks"][name] = {"status": "no_valid_span"}
                    else:
                        prob, q, count = result
                        rec["masks"][name] = {"status": "ok", "probabilities": prob.tolist(), "valid_spans": count,
                            "changed_assignments": int(np.count_nonzero(q != q0)) if len(q) == len(q0) else None,
                            "delta_true_nll": float(-math.log(max(prob[y], 1e-30)) + math.log(max(baseline[y], 1e-30)))}
                    del block, modified
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush(); records.append(rec)
                del x, original, starts, ends
                if j % 5 == 0 or j + 1 == len(predictions):
                    atomic(status, {"status": "ablating", "completed_answers": j + 1, "total_answers": len(predictions),
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                        "max_baseline_probability_error": max_prob_err, "max_original_assignment_difference": max_assign_diff,
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                        "disk_free_gib": round(shutil.disk_usage(out).free / 1024**3, 2),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        summary = {"status": "complete", "answers": len(records), "classes": classes,
                   "max_baseline_probability_error": max_prob_err, "max_original_assignment_difference": max_assign_diff,
                   "conditions": {}, "limitations": ["confirmation subset previously explored, not independent final test",
                    "recorded LoRA coordinates only", "source and task confounded", "masked features may be out of distribution",
                    "attention and input ablation do not establish parameter causality or SFT benefit"]}
        for name in masks:
            eligible = [r for r in records if r["masks"][name]["status"] == "ok"]
            ys = np.asarray([classes.index(r["operation"]) for r in eligible], dtype=np.int64)
            ps = np.asarray([r["masks"][name]["probabilities"] for r in eligible])
            bs = np.asarray([r["baseline"] for r in eligible])
            delta = [r["masks"][name]["delta_true_nll"] for r in eligible]
            item = {"eligible_answers": len(eligible), "excluded_answers": len(records) - len(eligible),
                "baseline_on_same_answers": metric(ys, bs, classes, 10),
                "ablation": metric(ys, ps, classes, 10),
                "delta_nll_group_bootstrap": group_bootstrap(delta, [r["group"] for r in eligible], cfg),
                "by_function": {}}
            for op in classes:
                subset = [r for r in eligible if r["operation"] == op]
                item["by_function"][op] = group_bootstrap([r["masks"][name]["delta_true_nll"] for r in subset],
                                                           [r["group"] for r in subset], cfg)
            summary["conditions"][name] = item
        atomic(out / "summary.json", summary)
        atomic(out / "manifest.json", {**provenance, "status": "complete",
               "per_answer_sha256": digest(out / "per_answer.jsonl"), "summary_sha256": digest(out / "summary.json"),
               "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "completed_answers": len(records),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
