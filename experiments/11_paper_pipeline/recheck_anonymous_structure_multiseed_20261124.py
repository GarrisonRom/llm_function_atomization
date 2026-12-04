#!/usr/bin/env python3
"""Additional label-blind K/initialization checks on saved SFT span gradients.

This job reads the anonymous capture and frozen 8192-D token projections only.
It does not consume function, source, or language labels. Results are exploratory.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from cluster_anonymous_spans import digest, keyhash, prepare_windows

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAPTURE = BASE / "gradient_capture/capture_fp32_v0_2"
PROJECTION = BASE / "blind_structure_ari06_posthoc_v0_2/projection"
CONFIG = ROOT / "configs/training/paper_pipeline_structure_20261123.json"
OUT = BASE / "anonymous_structure_k_multiseed_20261124_v1"
SEEDS = tuple(range(20261127, 20261137))
KS = (16, 4, 8, 32)
MAX_ITER = 100
MEMORY_FRACTION = 0.30
MIN_FREE_GIB = 12
EVAL_SALT = "anonymous-k-multiseed-eval-20261124-v1"


def atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def agreement(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """ARI and arithmetic-normalized mutual information on identical units."""
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("agreement requires paired nonempty 1-D assignments")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na, nb = int(ai.max()) + 1, int(bi.max()) + 1
    table = np.bincount(ai * nb + bi, minlength=na * nb).reshape(na, nb).astype(np.float64)
    n = float(table.sum())
    row, col = table.sum(axis=1), table.sum(axis=0)
    if n < 2:
        return 1.0, 1.0
    pairs = lambda v: v * (v - 1.0) / 2.0
    cells, ar, br, total = float(pairs(table).sum()), float(pairs(row).sum()), float(pairs(col).sum()), pairs(n)
    expected = ar * br / total
    denom = .5 * (ar + br) - expected
    ari = 1.0 if abs(denom) < 1e-15 else (cells - expected) / denom
    nonzero = table > 0
    expected_table = np.outer(row, col)
    mutual = float(np.sum((table[nonzero] / n) * np.log((table[nonzero] * n) / expected_table[nonzero])))
    p, q = row / n, col / n
    entropy_a = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
    entropy_b = -float(np.sum(q[q > 0] * np.log(q[q > 0])))
    divisor = entropy_a + entropy_b
    nmi = 1.0 if abs(divisor) < 1e-15 else 2.0 * mutual / divisor
    return float(ari), float(nmi)


def fit(x, weights, meta, k, seed, progress):
    # Same weighted spherical k-means initialization and update as prior code.
    first = min(range(len(meta)), key=lambda j: (
        keyhash(seed, meta[j]["answer"], meta[j]["start"], meta[j]["end"]),
        meta[j]["answer"], meta[j]["start"], meta[j]["end"]))
    used = {first}
    initial = [x[first]]
    for _ in range(1, k):
        near = (x @ torch.stack(initial).T).max(dim=1).values
        near[list(used)] = float("inf")
        j = int(torch.argmin(near))
        if j in used or not bool(torch.isfinite(near[j])):
            raise ValueError("not enough distinct initialization windows")
        used.add(j)
        initial.append(x[j])
    centers = torch.stack(initial)
    previous = None
    converged, reinitializations, iterations = False, 0, 0
    for iteration in range(MAX_ITER):
        sims = x @ centers.T
        assign = torch.argmax(sims, dim=1)
        if previous is not None and torch.equal(assign, previous):
            converged = True
            break
        sums = torch.zeros((k, x.shape[1]), dtype=torch.float32, device=x.device)
        for offset in range(0, x.shape[0], 2048):
            stop = min(offset + 2048, x.shape[0])
            sums.index_add_(0, assign[offset:stop], x[offset:stop] * weights[offset:stop, None])
        norms = torch.linalg.vector_norm(sums, dim=1)
        good = norms > 1e-20
        sums[good] /= norms[good, None]
        bad = torch.nonzero(~good).flatten().tolist()
        if bad:
            near = sims.max(dim=1).values
            near[list(used)] = float("inf")
            for c in bad:
                j = int(torch.argmin(near))
                if not bool(torch.isfinite(near[j])):
                    raise ValueError("cannot reinitialize an empty center")
                sums[c] = x[j]
                used.add(j)
                near[j] = float("inf")
        reinitializations += len(bad)
        centers, previous, iterations = sums, assign, iteration + 1
        if iterations % 5 == 0:
            progress(iterations)
    sims = x @ centers.T
    assign = torch.argmax(sims, dim=1)
    counts = torch.bincount(assign, minlength=k).cpu().numpy()
    objective = float((weights * (1.0 - sims.gather(1, assign[:, None])[:, 0])).sum().item())
    return centers, {"iterations": iterations, "converged": converged,
                     "reinitializations": reinitializations, "empty_clusters_final": int((counts == 0).sum()),
                     "training_windows_per_cluster": counts.tolist(), "weighted_objective": objective}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status = OUT / "status.json"
    try:
        atomic(status, {"status": "checking_anonymous_inputs", "elapsed_seconds": 0})
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        pm = json.loads((PROJECTION / "manifest.json").read_text(encoding="utf-8"))
        cs = json.loads((CAPTURE / "status.json").read_text(encoding="utf-8"))
        if pm["dimension"] != 8192 or cs["status"] != "complete":
            raise ValueError("requires complete captured gradients and the frozen 8192-D projection")
        if (digest(CAPTURE / "anonymous_answers.jsonl") != pm["anonymous_answers_sha256"] or
            digest(PROJECTION / "sequence_digests.jsonl") != pm["sequence_digests_sha256"]):
            raise ValueError("anonymous input digests differ")
        bags = [json.loads(x) for x in (CAPTURE / "anonymous_answers.jsonl").open(encoding="utf-8")]
        allowed = {"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"}
        if any(set(b) != allowed for b in bags):
            raise ValueError("unexpected information in label-blind answer manifest")
        if len({b["anonymous_answer_id"] for b in bags}) != len(bags):
            raise ValueError("duplicate anonymous answer IDs")
        records = [json.loads(x) for x in (PROJECTION / "sequence_digests.jsonl").open(encoding="utf-8")]
        if {r["anonymous_answer_id"] for r in records} != {b["anonymous_answer_id"] for b in bags}:
            raise ValueError("projected answers do not match capture")
        for n, r in enumerate(records, 1):
            if digest(PROJECTION / "sequences" / (r["anonymous_answer_id"] + ".npy")) != r["sha256"]:
                raise ValueError("projected token gradients changed")
            if n % 200 == 0:
                atomic(status, {"status": "checking_projected_sequences", "completed": n, "total": len(records),
                                "elapsed_seconds": round(time.monotonic() - started, 1)})
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if torch.cuda.mem_get_info()[0] < MIN_FREE_GIB * 1024**3:
            raise RuntimeError("less than the predeclared 12 GiB free GPU memory")
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        atomic(status, {"status": "preparing_anonymous_windows", "elapsed_seconds": round(time.monotonic() - started, 1)})
        train, train_meta, weights, train_info = prepare_windows(bags, CAPTURE, PROJECTION, cfg, "gradient_discovery")
        dev, dev_meta, _, dev_info = prepare_windows(bags, CAPTURE, PROJECTION, cfg, "gradient_development")
        group_by_answer = {b["anonymous_answer_id"]: b["anonymous_group_id"] for b in bags}
        group_parts = {}
        for b in bags:
            group_parts.setdefault(b["anonymous_group_id"], set()).add(b["partition"])
        if any(len(v) > 1 for v in group_parts.values()):
            raise ValueError("anonymous material group crosses partitions")
        # One answer-window per group; deterministic SHA256 ordering, no labels.
        one_per_group = {}
        one_per_answer = {}
        for j, m in enumerate(dev_meta):
            aid, s, e = m["answer"], m["start"], m["end"]
            key = (keyhash(EVAL_SALT, aid, s, e), aid, s, e)
            group = group_by_answer[aid]
            if group not in one_per_group or key < one_per_group[group][0]:
                one_per_group[group] = (key, j)
            if aid not in one_per_answer or key < one_per_answer[aid][0]:
                one_per_answer[aid] = (key, j)
        group_indices = np.asarray([one_per_group[g][1] for g in sorted(one_per_group)], dtype=np.int64)
        answer_indices = np.asarray([one_per_answer[a][1] for a in sorted(one_per_answer)], dtype=np.int64)
        if not len(group_indices) or not np.isfinite(train).all() or not np.isfinite(dev).all():
            raise ValueError("empty or nonfinite input vectors")
        atomic(OUT / "input_manifest.json", {"label_policy": "only anonymous IDs, group IDs, partition and token projections; no operation/source/language labels",
            "projection_manifest_sha256": digest(PROJECTION / "manifest.json"),
            "anonymous_answers_sha256": digest(CAPTURE / "anonymous_answers.jsonl"),
            "config_sha256": digest(CONFIG), "script_sha256": digest(Path(__file__)),
            "train_windows": len(train_meta), "development_windows": len(dev_meta),
            "development_answers": len(answer_indices), "development_material_groups": len(group_indices),
            "evaluation_rule": EVAL_SALT + ": minimum SHA256(answer,start,end) within group/answer",
            "k_values": list(KS), "initialization_seeds": list(SEEDS), "max_iterations": MAX_ITER,
            "gpu_memory_fraction_limit": MEMORY_FRACTION, "minimum_free_gpu_gib_at_start": MIN_FREE_GIB,
            "train_info": train_info, "dev_info": dev_info,
            "limitations": ["previously explored data", "fixed checkpoint and selected LoRA coordinates", "sampled windows for fitting and evaluation"]})
        x = torch.tensor(train, device="cuda")
        wt = torch.tensor(weights, device="cuda")
        dv = torch.tensor(dev, device="cuda")
        del train, weights
        completed = 0
        for k in KS:
            run_rows, all_centers, all_assign = [], [], []
            for seed in SEEDS:
                def progress(it):
                    atomic(status, {"status": "fitting", "k": k, "seed": seed, "iteration": it,
                                    "completed_fits": completed, "total_fits": len(KS)*len(SEEDS),
                                    "elapsed_seconds": round(time.monotonic() - started, 1)})
                progress(0)
                centers, info = fit(x, wt, train_meta, k, seed, progress)
                center_np = centers.cpu().numpy()
                assigns = torch.argmax(dv @ centers.T, dim=1).cpu().numpy()
                np.save(OUT / f"centers_k{k:02d}_seed{seed}.npy", center_np)
                np.save(OUT / f"dev_assign_k{k:02d}_seed{seed}.npy", assigns.astype(np.int16))
                info.update({"k": k, "seed": seed, "development_cluster_counts": np.bincount(assigns, minlength=k).tolist(),
                             "center_sha256": digest(OUT / f"centers_k{k:02d}_seed{seed}.npy"),
                             "assignment_sha256": digest(OUT / f"dev_assign_k{k:02d}_seed{seed}.npy")})
                atomic(OUT / f"run_k{k:02d}_seed{seed}.json", info)
                run_rows.append(info)
                all_centers.append(center_np)
                all_assign.append(assigns)
                completed += 1
            comparisons = []
            for a, b in itertools.combinations(range(len(SEEDS)), 2):
                sim = all_centers[a] @ all_centers[b].T
                left, right = linear_sum_assignment(-sim)
                row = {"seed_a": SEEDS[a], "seed_b": SEEDS[b],
                       "center_matching_mean_cosine": float(np.mean(sim[left, right])),
                       "center_matching_cosines": sim[left, right].tolist(),
                       "matching_pairs": list(map(list, zip(left.tolist(), right.tolist())))}
                for name, ids in (("material_group", group_indices), ("answer", answer_indices),
                                  ("window_descriptive_only", np.arange(len(dev_meta)))):
                    aa, bb = all_assign[a][ids], all_assign[b][ids]
                    ari, nmi = agreement(aa, bb)
                    row[name] = {"n": int(len(ids)), "ari": ari, "nmi_arithmetic": nmi}
                comparisons.append(row)
            atomic(OUT / f"comparisons_k{k:02d}.json", {"k": k, "runs": run_rows, "comparisons": comparisons,
                "pair_count": len(comparisons), "material_group_median_ari": float(np.median([r["material_group"]["ari"] for r in comparisons])),
                "material_group_median_nmi": float(np.median([r["material_group"]["nmi_arithmetic"] for r in comparisons])),
                "median_center_cosine": float(np.median([r["center_matching_mean_cosine"] for r in comparisons])),
                "interpretation": "45 seed pairs share data and fits; pairs are not independent replications"})
        atomic(status, {"status": "complete", "completed_fits": completed, "total_fits": len(KS)*len(SEEDS),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
