#!/usr/bin/env python3
"""Ablate frozen classifier inputs by actual LoRA gradient coordinates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

from classify_answer_bags import group_bootstrap
from train_sft_baselines import atomic, digest

ROOT = Path(__file__).resolve().parents[2]


def get_blocks(coords, seeds):
    p = coords["selected_count"]
    positions = np.arange(p, dtype=np.int64)
    names, offsets = [None] * p, np.zeros(p, dtype=np.int64)
    layers = np.zeros(p, dtype=np.int32)
    grouped = defaultdict(list)
    for e in coords["coordinates"]:
        for j, idx in enumerate(range(e["start"], e["end"])):
            if names[idx] is not None:
                raise ValueError("overlapping coordinates")
            names[idx], offsets[idx], layers[idx] = e["name"], j, e["layer"]
        grouped["layer_" + str(e["layer"])].extend(range(e["start"], e["end"]))
        grouped["module_" + e["module"]].extend(range(e["start"], e["end"]))
        grouped["factor_" + e["factor"]].extend(range(e["start"], e["end"]))
    if any(name is None for name in names):
        raise ValueError("incomplete coordinate list")
    blocks, details = {}, {}
    for name, inds in sorted(grouped.items()):
        original = np.asarray(sorted(inds), dtype=np.int64)
        blocks[name] = original
        details[name] = {"kind": "predefined", "size": len(original)}
        outside = np.ones(p, dtype=bool)
        outside[original] = False
        unique_layer = np.unique(layers[original])
        same_layer = positions[outside & (layers == unique_layer[0])] if len(unique_layer) == 1 else np.array([], dtype=np.int64)
        if len(same_layer) >= len(original):
            eligible, scope = same_layer, "same_layer"
        else:
            eligible, scope = positions[outside], "all_other_trainable_coordinates"
        for seed in seeds:
            key = name + "__random_" + str(seed)
            if len(eligible) < len(original):
                details[key] = {"kind": "matched_random", "parent": name, "seed": seed,
                                "status": "insufficient_other_coordinates", "eligible": len(eligible)}
                continue
            def rank(j):
                text = f"{seed}|{name}|{names[j]}|{offsets[j]}".encode("utf-8")
                return (hashlib.sha256(text).digest(), int(j))
            selected = np.asarray(sorted(sorted(eligible.tolist(), key=rank)[:len(original)]), dtype=np.int64)
            blocks[key] = selected
            details[key] = {"kind": "matched_random", "parent": name, "seed": seed, "scope": scope,
                            "size": len(selected), "eligible": len(eligible),
                            "complete_complement": len(selected) == len(eligible)}
    return blocks, details, names, offsets


def ablated_histogram(raw, token_projection, index, bucket, sign, starts, ends, centers, window_batch):
    length, dim = token_projection.shape
    chosen = torch.as_tensor(index, dtype=torch.long, device="cuda")
    block_bucket = bucket[chosen]
    block_values = raw.index_select(1, chosen) * sign[chosen][None, :]
    projected = torch.zeros((length, dim), dtype=torch.float32, device="cuda")
    projected.scatter_add_(1, block_bucket[None, :].expand(length, -1), block_values)
    features = token_projection - projected
    prefix = torch.cat([torch.zeros((1, dim), dtype=torch.float64, device="cuda"),
                        torch.cumsum(features, dim=0, dtype=torch.float64)], dim=0)
    counts = torch.zeros((11, centers.shape[0]), dtype=torch.float64, device="cuda")
    total = torch.zeros(11, dtype=torch.float64, device="cuda")
    for i in range(0, len(starts), window_batch):
        ss, ee = starts[i:i + window_batch], ends[i:i + window_batch]
        vectors = (prefix[ee] - prefix[ss]).float()
        norm = torch.linalg.vector_norm(vectors, dim=1)
        good = torch.isfinite(norm) & (norm > 0)
        if bool(good.any()):
            assign = torch.argmax((vectors[good] / norm[good, None]) @ centers.T, dim=1)
            widths = ee[good] - ss[good] - 5
            if bool(((widths < 0) | (widths > 10)).any()):
                raise ValueError("window width outside 5 to 15")
            flat = widths * centers.shape[0] + assign
            counts += torch.bincount(flat, minlength=11 * centers.shape[0]).reshape(11, -1).double()
            total += torch.bincount(widths, minlength=11).double()
    valid = total > 0
    if not bool(valid.any()):
        return None, 0
    h = (counts[valid] / total[valid, None]).mean(dim=0)
    return h.cpu().numpy(), int(total.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    bcfg = json.loads((ROOT / cfg["classification_config"]).read_text(encoding="utf-8"))
    capture = ROOT / cfg["gradient_output_directory"] / cfg["capture_name"]
    sft = ROOT / cfg["sft_directory"]
    structure = ROOT / cfg["structure_directory"]
    projection, clusters = structure / "projection", structure / "clusters"
    classification = ROOT / cfg["classification_directory"]
    cm = json.loads((classification / "manifest.json").read_text(encoding="utf-8"))
    pm = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((clusters / "summary.json").read_text(encoding="utf-8"))
    coordinate_path = sft / "parameter_coordinates.json"
    center_path = clusters / f"centers_k{sm['selected_k']:02d}_seed{sm['selected_seed']}.npy"
    if (cm.get("status") != "complete" or sm.get("status") != "anonymous_structure_frozen" or
            digest(classification / "predictions.jsonl") != cm["predictions_sha256"] or
            digest(classification / "anonymous_structure_model.npz") != cm["model_sha256"]["anonymous_structure"] or
            digest(clusters / "summary.json") != cm["anonymous_structure_summary_sha256"] or
            digest(center_path) != sm["selected_centers_sha256"] or
            digest(projection / "countsketch_map.npz") != pm["countsketch_map_sha256"] or
            digest(projection / "sequence_digests.jsonl") != pm["sequence_digests_sha256"] or
            digest(clusters / "assignment_digests.jsonl") != sm["assignment_digests_sha256"] or
            digest(coordinate_path) != pm["coordinate_sha256"]):
        raise ValueError("frozen input artifacts changed")
    if cfg["gpu_max_memory_fraction"] > .35 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource settings exceed contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    coords = json.loads(coordinate_path.read_text(encoding="utf-8"))
    blocks, block_details, names, offsets = get_blocks(coords, cfg["random_seeds"])
    bagmap = {r["anonymous_answer_id"]: r for r in
              (json.loads(x) for x in (capture / "anonymous_answers.jsonl").open(encoding="utf-8"))}
    proj_hashes = {r["anonymous_answer_id"]: r["sha256"] for r in
                   (json.loads(x) for x in (projection / "sequence_digests.jsonl").open(encoding="utf-8"))}
    assign_hashes = {r["anonymous_answer_id"]: r["sha256"] for r in
                     (json.loads(x) for x in (clusters / "assignment_digests.jsonl").open(encoding="utf-8"))}
    rows = [r for r in (json.loads(x) for x in (classification / "predictions.jsonl").open(encoding="utf-8"))
            if r["partition"] == cfg["partition"]]
    rows.sort(key=lambda r: r["aid"])
    if len({r["aid"] for r in rows}) != len(rows) or not rows:
        raise ValueError("empty or duplicate confirmation answers")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(2)
        with np.load(projection / "countsketch_map.npz", allow_pickle=False) as c:
            bucket = torch.as_tensor(c["bucket"].copy(), dtype=torch.long, device="cuda")
            sign = torch.as_tensor(c["sign"].copy(), dtype=torch.float32, device="cuda")
        centers = torch.as_tensor(np.load(center_path, allow_pickle=False), dtype=torch.float32, device="cuda")
        with np.load(classification / "anonymous_structure_model.npz", allow_pickle=False) as m:
            weight, bias = m["weights"].copy(), m["bias"].copy()
        np.savez_compressed(out / "coordinate_masks.npz", **blocks)
        samples = defaultdict(list)
        energy_sum = np.zeros((4, coords["selected_count"]), dtype=np.float64)
        energy_count = Counter()
        skipped = Counter()
        with (out / "answer_ablation.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for i, row in enumerate(rows):
                if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                    raise RuntimeError("disk reserve reached")
                aid, op = row["aid"], row["operation"]
                if row["histogram"] is None or row["probabilities"]["anonymous_structure"] is None:
                    skipped["originally_unclassifiable"] += 1
                    continue
                bag = bagmap[aid]
                seq = capture / "sequences" / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                raw_path, span_path = seq / "token_gradients.npy", seq / "span_index.npz"
                proj_path = projection / "sequences" / (aid + ".npy")
                assignment = clusters / "anonymous_assignments" / (aid + ".npz")
                if (meta.get("status") != "batch_reconstruction_verified" or digest(raw_path) != meta["gradient_sha256"] or
                    digest(span_path) != meta["span_index_sha256"] or digest(proj_path) != proj_hashes.get(aid) or
                    digest(assignment) != assign_hashes.get(aid)):
                    raise ValueError("confirmation gradient or frozen structure changed")
                with np.load(span_path, allow_pickle=False) as z, np.load(assignment, allow_pickle=False) as a:
                    starts, ends = z["start"].copy(), z["end"].copy()
                    representative = np.flatnonzero(a["representative_decision"] == 1)
                if len(starts) != meta["span_count"]:
                    raise ValueError("candidate count mismatch")
                raw_cpu = np.load(raw_path, mmap_mode="r", allow_pickle=False)
                length = bag["answer_length"]
                if raw_cpu.shape != (length + 1, coords["selected_count"]):
                    raise ValueError("raw gradient shape mismatch")
                energy = []
                for j in representative.tolist():
                    g = np.sum(raw_cpu[int(starts[j]):int(ends[j])], axis=0, dtype=np.float64)
                    square = np.square(g)
                    denom = float(square.sum())
                    if math.isfinite(denom) and denom > 0:
                        energy.append(square / denom)
                per_answer_energy = np.mean(energy, axis=0) if energy else None
                if per_answer_energy is not None:
                    energy_sum[cfg["operations"].index(op)] += per_answer_energy
                    energy_count[op] += 1
                raw = torch.as_tensor(np.array(raw_cpu[:length], copy=True), dtype=torch.float32, device="cuda")
                projected = torch.as_tensor(np.load(proj_path, allow_pickle=False), dtype=torch.float32, device="cuda")
                ss = torch.as_tensor(starts.astype(np.int64), dtype=torch.long, device="cuda")
                ee = torch.as_tensor(ends.astype(np.int64), dtype=torch.long, device="cuda")
                yy = cfg["operations"].index(op)
                original_prob = row["probabilities"]["anonymous_structure"][yy]
                original_loss = -math.log(max(original_prob, 1e-300))
                for name, index in blocks.items():
                    h, valid_count = ablated_histogram(raw, projected, index, bucket, sign, ss, ee, centers,
                                                        cfg["window_batch_size"])
                    if h is None:
                        skipped[name + ":unclassifiable_after_ablation"] += 1
                        rec = {"aid": aid, "group": row["group"], "operation": op, "block": name,
                               "status": "unclassifiable_after_ablation", "valid_windows": valid_count}
                    else:
                        logits = h @ weight + bias
                        logits -= logits.max()
                        prob = np.exp(logits)
                        prob /= prob.sum()
                        loss = -math.log(max(float(prob[yy]), 1e-300))
                        delta = loss - original_loss
                        energy_value = float(per_answer_energy[index].sum()) if per_answer_energy is not None else None
                        rec = {"aid": aid, "group": row["group"], "operation": op, "block": name,
                               "status": "scored", "original_true_label_nll": original_loss,
                               "ablated_true_label_nll": loss, "delta_true_label_nll": delta,
                               "original_predicted": int(np.argmax(row["probabilities"]["anonymous_structure"])),
                               "ablated_predicted": int(np.argmax(prob)), "valid_windows": valid_count,
                               "representative_span_energy_share": energy_value}
                        samples[(name, op)].append((delta, row["group"], energy_value))
                    log.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                if i % 10 == 0:
                    log.flush()
                    atomic(status, {"status": "ablating_gradient_inputs", "answers": i + 1,
                        "total_answers": len(rows), "blocks": len(blocks),
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                        "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
                del raw, projected, ss, ee
        summaries = []
        for (name, op), values in sorted(samples.items()):
            delta = [x[0] for x in values]
            group = [x[1] for x in values]
            energies = [x[2] for x in values if x[2] is not None]
            summaries.append({"block": name, "operation": op, "paired_valid_answers": len(values),
                "mean_delta_true_label_nll_answers": float(np.mean(delta)),
                "material_group_bootstrap": group_bootstrap(delta, group, bcfg),
                "energy_answers": len(energies), "mean_representative_span_energy_share":
                    float(np.mean(energies)) if energies else None})
        top = {}
        for oi, op in enumerate(cfg["operations"]):
            if not energy_count[op]:
                top[op] = []
                continue
            energy_sum[oi] /= energy_count[op]
            ranking = np.lexsort((np.arange(coords["selected_count"]), -energy_sum[oi]))[:32]
            top[op] = [{"coordinate": int(j), "parameter_name": names[j], "parameter_flat_index": int(offsets[j]),
                        "mean_normalized_gradient_energy": float(energy_sum[oi, j])} for j in ranking]
        np.savez_compressed(out / "coordinate_energy.npz", mean_energy_by_operation=energy_sum)
        atomic(out / "summary.json", {"status": "complete", "blocks": block_details, "results": summaries,
            "energy_answer_counts": dict(energy_count), "top_32_energy_coordinates_by_operation": top,
            "skipped": dict(skipped), "answers_considered": len(rows),
            "limitations": ["Ablation changes classifier input, not model parameters or training.",
                "Coordinate energy is not classifier importance, functional neurons, or causal mechanism.",
                "Only Q/V LoRA parameters of selected layers are observed; LoRA parametrization affects coordinates.",
                "Two matched random coordinate sets are exploratory; complete-complement controls can be identical.",
                "All candidates in a bag are correlated; bootstrap unit is the identified material group."]})
        atomic(out / "manifest.json", {"status": "complete", "summary_sha256": digest(out / "summary.json"),
            "answer_ablation_sha256": digest(out / "answer_ablation.jsonl"),
            "coordinate_masks_sha256": digest(out / "coordinate_masks.npz"),
            "coordinate_energy_sha256": digest(out / "coordinate_energy.npz"),
            "classification_manifest_sha256": digest(classification / "manifest.json"),
            "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__))})
        atomic(status, {"status": "complete", "answers": len(rows),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
