#!/usr/bin/env python3
"""Label-free spherical span structure, model selection, and representatives."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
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


def answer_windows(bag, capture, projection):
    aid = bag["anonymous_answer_id"]
    features = np.load(projection / "sequences" / (aid + ".npy"), mmap_mode="r", allow_pickle=False)
    seq = capture / "sequences" / aid
    metadata = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("status") != "batch_reconstruction_verified" or
            digest(seq / "span_index.npz") != metadata["span_index_sha256"]):
        raise ValueError("unverified or changed span index")
    with np.load(seq / "span_index.npz", allow_pickle=False) as z:
        starts, ends = z["start"].copy(), z["end"].copy()
    if (features.shape[0] != bag["answer_length"] or len(starts) != len(ends) or
            len(starts) != metadata["span_count"]):
        raise ValueError("anonymous answer feature or span size mismatch")
    prefix = np.vstack([np.zeros((1, features.shape[1]), dtype=np.float64),
                        np.cumsum(features, axis=0, dtype=np.float64)])
    return starts, ends, prefix


def prepare_windows(bags, capture, projection, cfg, partition):
    vectors, metadata, raw_weights = [], [], []
    usable_answers, missing = 0, 0
    for bag in sorted((b for b in bags if b["partition"] == partition), key=lambda b: b["anonymous_answer_id"]):
        starts, ends, prefix = answer_windows(bag, capture, projection)
        aid, per_length = bag["anonymous_answer_id"], {}
        lengths = ends - starts
        for width in sorted(set(lengths.tolist())):
            indexes = np.flatnonzero(lengths == width).tolist()
            if partition == "gradient_discovery":
                indexes.sort(key=lambda j: (keyhash(cfg["seed"], aid, width, int(starts[j])),
                                            int(starts[j]), int(ends[j])))
                limit = cfg["cluster_fit_windows_per_answer_per_length"]
            else:
                indexes.sort(key=lambda j: (keyhash(cfg["seed"], "valid", aid, int(starts[j]), int(ends[j])),
                                            int(starts[j]), int(ends[j])))
                limit = cfg["development_windows_per_answer"]
            local = []
            for j in indexes:
                vector = (prefix[int(ends[j])] - prefix[int(starts[j])]).astype(np.float32)
                norm = float(np.linalg.norm(vector))
                if math.isfinite(norm) and norm > 0:
                    local.append((j, vector / norm))
                if len(local) >= limit:
                    break
            if local:
                per_length[int(width)] = local
        if not per_length:
            missing += 1
            continue
        usable_answers += 1
        if partition == "gradient_discovery":
            for width, local in sorted(per_length.items()):
                for j, vec in local:
                    vectors.append(vec)
                    metadata.append({"answer": aid, "start": int(starts[j]), "end": int(ends[j]), "span_index": j})
                    raw_weights.append(1.0 / (len(per_length) * len(local)))
        else:
            all_local = [(keyhash(cfg["seed"], "valid", aid, int(starts[j]), int(ends[j])), j, vec)
                         for local in per_length.values() for j, vec in local]
            all_local.sort(key=lambda x: (x[0], int(starts[x[1]]), int(ends[x[1]])))
            for h, j, vec in all_local[:cfg["development_windows_per_answer"]]:
                vectors.append(vec)
                metadata.append({"answer": aid, "start": int(starts[j]), "end": int(ends[j]), "span_index": j,
                                 "valid_hash": h})
                raw_weights.append(1.0)
    if not vectors:
        raise ValueError("no nonzero anonymous windows in " + partition)
    if partition != "gradient_discovery":
        order = sorted(range(len(metadata)), key=lambda j: (metadata[j]["valid_hash"], metadata[j]["answer"],
                                                            metadata[j]["start"], metadata[j]["end"]))
        order = order[:cfg["development_windows_maximum"]]
    else:
        order = sorted(range(len(metadata)), key=lambda j: (metadata[j]["answer"], metadata[j]["start"], metadata[j]["end"]))
    x = np.stack([vectors[j] for j in order]).astype(np.float32, copy=False)
    meta = [metadata[j] for j in order]
    weights = np.asarray([raw_weights[j] for j in order], dtype=np.float32)
    if partition == "gradient_discovery":
        weights /= usable_answers
    return x, meta, weights, {"usable_answers": usable_answers, "answers_without_valid_windows": missing}


def fit_centers(x, weights, meta, k, seed, max_iter):
    if x.shape[0] < k:
        raise ValueError("fewer windows than clusters")
    first = min(range(len(meta)), key=lambda j: (keyhash(seed, meta[j]["answer"], meta[j]["start"], meta[j]["end"]),
                                                meta[j]["answer"], meta[j]["start"], meta[j]["end"]))
    used = {first}
    centers = [x[first]]
    for _ in range(1, k):
        nearest = (x @ torch.stack(centers).T).max(dim=1).values
        nearest[list(used)] = float("inf")
        choice = int(torch.argmin(nearest))
        if choice in used or not bool(torch.isfinite(nearest[choice])):
            raise ValueError("insufficient initialization candidates")
        used.add(choice)
        centers.append(x[choice])
    centers = torch.stack(centers)
    previous, history, converged = None, [], False
    for iteration in range(max_iter):
        sim = x @ centers.T
        assignment = torch.argmax(sim, dim=1)
        if previous is not None and torch.equal(assignment, previous):
            converged = True
            break
        sums = torch.zeros((k, x.shape[1]), dtype=torch.float32, device="cuda")
        for start in range(0, x.shape[0], 2048):
            end = min(start + 2048, x.shape[0])
            sums.index_add_(0, assignment[start:end], x[start:end] * weights[start:end, None])
        norms = torch.linalg.vector_norm(sums, dim=1)
        bad = torch.nonzero(norms <= 1e-20).flatten().tolist()
        good = norms > 1e-20
        sums[good] /= norms[good, None]
        if bad:
            nearest = sim.max(dim=1).values
            nearest[list(used)] = float("inf")
            for cluster in bad:
                choice = int(torch.argmin(nearest))
                if not bool(torch.isfinite(nearest[choice])):
                    raise ValueError("cannot reinitialize empty cluster")
                sums[cluster] = x[choice]
                used.add(choice)
                nearest[choice] = float("inf")
        centers = sums
        history.append({"iteration": iteration + 1, "reinitialized": len(bad)})
        previous = assignment
    similarities = x @ centers.T
    assignment = torch.argmax(similarities, dim=1)
    counts = torch.bincount(assignment, minlength=k)
    if bool((counts == 0).any()):
        raise ValueError("empty final cluster")
    objective = float((weights * (1.0 - similarities.gather(1, assignment[:, None])[:, 0])).sum())
    return centers, assignment, objective, history, converged


def ari(a, b):
    n = len(a)
    if n < 2:
        return None
    cells, rows, cols = Counter(zip(a.tolist(), b.tolist(), strict=True)), Counter(a.tolist()), Counter(b.tolist())
    choose2 = lambda x: x * (x - 1) / 2
    i = sum(choose2(v) for v in cells.values())
    aa, bb = sum(choose2(v) for v in rows.values()), sum(choose2(v) for v in cols.values())
    expected = aa * bb / choose2(n)
    denom = .5 * (aa + bb) - expected
    return float((i - expected) / denom) if denom else None


def silhouette(distance, assigned, dev_meta):
    ids = np.asarray([x["answer"] for x in dev_meta])
    vals = defaultdict(list)
    valid = 0
    for i in range(len(assigned)):
        other_answer = ids != ids[i]
        own = (assigned == assigned[i]) & other_answer
        others = sorted(set(assigned[other_answer].tolist()) - {int(assigned[i])})
        if not own.any() or not others:
            continue
        a = float(np.mean(distance[i, own]))
        b = min(float(np.mean(distance[i, (assigned == c) & other_answer])) for c in others)
        if max(a, b) == 0:
            continue
        vals[ids[i]].append((b - a) / max(a, b))
        valid += 1
    score = float(np.mean([np.mean(x) for x in vals.values()])) if vals else None
    return score, valid / len(assigned) if len(assigned) else 0.0, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    capture = ROOT / cfg["gradient_output_directory"] / cfg["capture_name"]
    output = ROOT / cfg["output_directory"]
    projection = output / "projection"
    project_manifest = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    if (project_manifest["status"] != "anonymous_projection_complete_not_clustered" or
            project_manifest["config_sha256"] != digest(config_path) or
            project_manifest["anonymous_answers_sha256"] != digest(capture / "anonymous_answers.jsonl") or
            project_manifest["sequence_digests_sha256"] != digest(projection / "sequence_digests.jsonl")):
        raise ValueError("anonymous projection is incomplete or changed")
    if cfg["gpu_max_memory_fraction"] > .4 or not torch.cuda.is_available():
        raise ValueError("invalid GPU limit or no CUDA")
    if torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    out = output / "clusters"
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    status = out / "status.json"
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        bags = [json.loads(line) for line in (capture / "anonymous_answers.jsonl").open(encoding="utf-8")]
        if any(set(b) != {"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"} for b in bags):
            raise ValueError("anonymous bag contains unexpected fields")
        projection_digests = [json.loads(line) for line in (projection / "sequence_digests.jsonl").open(encoding="utf-8")]
        if (len(projection_digests) != len(bags) or
                {r["anonymous_answer_id"] for r in projection_digests} != {b["anonymous_answer_id"] for b in bags}):
            raise ValueError("projection digest entries do not match the anonymous answers")
        for entry in projection_digests:
            if digest(projection / "sequences" / (entry["anonymous_answer_id"] + ".npy")) != entry["sha256"]:
                raise ValueError("anonymous token projection changed")
        atomic(status, {"status": "preparing_anonymous_fit_windows"})
        train_np, train_meta, weights_np, train_info = prepare_windows(bags, capture, projection, cfg, "gradient_discovery")
        dev_np, dev_meta, _, dev_info = prepare_windows(bags, capture, projection, cfg, "gradient_development")
        x = torch.tensor(train_np, device="cuda")
        weights = torch.tensor(weights_np, device="cuda")
        dev = torch.tensor(dev_np, device="cuda")
        dev_distance = (1.0 - dev @ dev.T).clamp_min(0).cpu().numpy()
        results, center_bank = [], {}
        for k in cfg["cluster_candidates"]:
            trials = []
            for seed in cfg["cluster_initialization_seeds"]:
                atomic(status, {"status": "fitting_anonymous_centers", "clusters": k, "seed": seed,
                                "elapsed_seconds": round(time.monotonic() - started, 1)})
                try:
                    centers, assign, objective, history, converged = fit_centers(
                        x, weights, train_meta, k, seed, cfg["cluster_max_iterations"])
                    c_np, a_np = centers.cpu().numpy(), assign.cpu().numpy()
                    answer_counts = {str(c): len({train_meta[j]["answer"] for j in np.flatnonzero(a_np == c)})
                                     for c in range(k)}
                    trials.append({"seed": seed, "objective": objective, "history": history,
                                   "converged": converged, "answers_per_cluster": answer_counts})
                    center_bank[(k, seed)] = c_np
                    np.save(out / f"centers_k{k:02d}_seed{seed}.npy", c_np)
                except (ValueError, RuntimeError) as exc:
                    trials.append({"seed": seed, "error": str(exc)})
            successful = [t for t in trials if "objective" in t]
            if not successful:
                results.append({"k": k, "trials": trials, "passed": False, "reason": "all_initializations_failed"})
                continue
            best = min(successful, key=lambda t: (t["objective"], t["seed"]))
            best_centers = torch.tensor(center_bank[(k, best["seed"])], device="cuda")
            assigned = torch.argmax(dev @ best_centers.T, dim=1).cpu().numpy()
            sil, coverage, valid = silhouette(dev_distance, assigned, dev_meta)
            dev_assignments = [torch.argmax(dev @ torch.tensor(center_bank[(k, t["seed"])], device="cuda").T, dim=1).cpu().numpy()
                               for t in successful]
            aris = [ari(dev_assignments[i], dev_assignments[j]) for i in range(len(dev_assignments))
                    for j in range(i + 1, len(dev_assignments))]
            median_ari = float(np.median(aris)) if len(aris) == 10 and all(x is not None for x in aris) else None
            minimum_answers = min(best["answers_per_cluster"].values())
            passed = (len(successful) == len(cfg["cluster_initialization_seeds"]) and sil is not None and
                      coverage >= cfg["minimum_silhouette_coverage"] and
                      minimum_answers >= cfg["minimum_cluster_answers"] and median_ari is not None and
                      median_ari >= cfg["minimum_median_ari"])
            results.append({"k": k, "best_seed": best["seed"], "development_silhouette": sil,
                            "silhouette_coverage": coverage, "silhouette_valid_windows": valid,
                            "median_initialization_ari": median_ari, "initialization_aris": aris,
                            "minimum_training_answers_per_cluster": minimum_answers,
                            "passed": passed, "trials": trials})
        accepted = [r for r in results if r.get("passed")]
        atomic(out / "model_selection.json", {"settings": results, "train": train_info, "development": dev_info,
                                              "training_windows": len(train_meta), "development_windows": len(dev_meta)})
        if not accepted:
            raise RuntimeError("no anonymous structure passed the predeclared stability criteria")
        chosen = min(accepted, key=lambda r: (-r["development_silhouette"], r["k"]))
        k, seed = chosen["k"], chosen["best_seed"]
        centers = torch.tensor(center_bank[(k, seed)], device="cuda")
        del x, dev, dev_distance
        torch.cuda.empty_cache()
        assignment_dir = out / "anonymous_assignments"
        assignment_dir.mkdir()
        assignment_digests = []
        all_counts = Counter()
        for index, bag in enumerate(bags):
            starts, ends, prefix = answer_windows(bag, capture, projection)
            count = len(starts)
            cluster = np.full(count, -1, dtype=np.int16)
            near = np.full(count, np.nan, dtype=np.float32)
            margin = np.full(count, np.nan, dtype=np.float32)
            for start in range(0, count, 512):
                stop = min(start + 512, count)
                values = (prefix[ends[start:stop]] - prefix[starts[start:stop]]).astype(np.float32)
                v = torch.tensor(values, device="cuda")
                norms = torch.linalg.vector_norm(v, dim=1)
                ok = torch.isfinite(norms) & (norms > 0)
                if bool(ok.any()):
                    sims = (v[ok] / norms[ok, None]) @ centers.T
                    # torch.argmax chooses the lowest cluster index on ties.
                    best_id = torch.argmax(sims, dim=1)
                    best_value = sims.gather(1, best_id[:, None])[:, 0]
                    other_sims = sims.clone()
                    other_sims.scatter_(1, best_id[:, None], float("-inf"))
                    other_value = other_sims.max(dim=1).values
                    pos = np.flatnonzero(ok.cpu().numpy()) + start
                    cluster[pos] = best_id.cpu().numpy().astype(np.int16)
                    near[pos] = best_value.cpu().numpy()
                    margin[pos] = (best_value - other_value).cpu().numpy()
            score = near + margin
            decision = np.zeros(count, dtype=np.uint8)
            blocked_by = np.full(count, -1, dtype=np.int32)
            valid = np.flatnonzero(cluster >= 0)
            ranking = valid[np.lexsort((ends[valid], starts[valid], -score[valid]))]
            chosen_indexes = []
            for j in ranking.tolist():
                if len(chosen_indexes) >= cfg["max_representatives_per_answer"]:
                    decision[j] = 3
                    continue
                blockers = [a for a in chosen_indexes if max(0, min(int(ends[j]), int(ends[a])) -
                            max(int(starts[j]), int(starts[a]))) > cfg["maximum_representative_overlap_tokens"]]
                if blockers:
                    decision[j], blocked_by[j] = 2, blockers[0]
                else:
                    decision[j] = 1
                    chosen_indexes.append(j)
            target = assignment_dir / (bag["anonymous_answer_id"] + ".npz")
            np.savez_compressed(target, cluster_id=cluster, core_cosine=near, margin=margin,
                                unsupervised_score=score, representative_decision=decision, blocked_by=blocked_by)
            assignment_digests.append({"anonymous_answer_id": bag["anonymous_answer_id"], "sha256": digest(target)})
            all_counts.update({"answers": 1, "candidate_spans": count, "zero_or_invalid": count - len(valid),
                               "representatives": len(chosen_indexes)})
            if index % 20 == 0:
                atomic(status, {"status": "assigning_anonymous_spans", "answers": index + 1,
                                "total_answers": len(bags), "selected_k": k,
                                "elapsed_seconds": round(time.monotonic() - started, 1)})
        digest_path = out / "assignment_digests.jsonl"
        with digest_path.open("x", encoding="utf-8", newline="\n") as f:
            for item in assignment_digests:
                f.write(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n")
        atomic(out / "summary.json", {"status": "anonymous_structure_frozen", "selected_k": k,
            "selected_seed": seed, "selected_centers_sha256": digest(out / f"centers_k{k:02d}_seed{seed}.npy"),
            "model_selection_sha256": digest(out / "model_selection.json"), "counts": dict(all_counts),
            "assignment_digests_sha256": digest(digest_path),
            "anonymous_answers_sha256": digest(capture / "anonymous_answers.jsonl"),
            "projection_manifest_sha256": digest(projection / "manifest.json"),
            "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
            "decision_codes": {"0": "invalid_projection", "1": "representative_selected",
                               "2": "overlap_blocked", "3": "representative_limit_reached"},
            "label_visibility": cfg["label_visibility"]})
        atomic(status, {"status": "complete", "selected_k": k, "counts": dict(all_counts),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
