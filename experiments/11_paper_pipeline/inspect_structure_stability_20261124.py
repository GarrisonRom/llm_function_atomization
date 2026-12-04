#!/usr/bin/env python3
"""Unlabelled group-level stability diagnostic for saved k=16 initialisations."""
from __future__ import annotations

from collections import defaultdict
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

from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2"
PROJECTION = BASE / "blind_structure_ari06_posthoc_v0_2/projection"
FROZEN = BASE / "blind_structure_ari06_posthoc_v0_2/clusters"
FITS = BASE / "blind_structure_v0_1/clusters"
OUT = BASE / "structure_stability_holdout_20261124_v1"
SEEDS = tuple(range(20261122, 20261127))
SAMPLE_SEED = "stability-20261124-v1"
PARTITIONS = ("gradient_development", "gradient_confirmation")


def atomic(path, obj):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sample_hash(aid, start, end):
    text = f"{SAMPLE_SEED}|{aid}|{start}|{end}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), start, end


def ari(table):
    n = float(table.sum())
    if n < 2:
        return None
    choose2 = lambda x: x * (x - 1.0) / 2.0
    cells = float(choose2(table).sum())
    rows = float(choose2(table.sum(axis=1)).sum())
    cols = float(choose2(table.sum(axis=0)).sum())
    expected = rows * cols / choose2(n)
    denominator = .5 * (rows + cols) - expected
    if denominator == 0 or not math.isfinite(denominator):
        return None
    value = (cells - expected) / denominator
    return float(value) if math.isfinite(value) else None


def summarize(rows):
    if not rows:
        return {"status": "empty", "windows": 0}
    groups = sorted({r["group"] for r in rows})
    group_index = {g: j for j, g in enumerate(groups)}
    label = np.asarray([r["assignments"] for r in rows], dtype=np.int64)
    group = np.asarray([group_index[r["group"]] for r in rows], dtype=np.int64)
    pairs = [(a, b) for a in range(len(SEEDS)) for b in range(a + 1, len(SEEDS))]
    codes = [label[:, a] * 16 + label[:, b] for a, b in pairs]
    full = [ari(np.bincount(code, minlength=256).reshape(16, 16)) for code in codes]
    valid = [v for v in full if v is not None]
    rng = np.random.Generator(np.random.PCG64(20261124))
    medians = []
    for _ in range(500):
        sampled = rng.integers(0, len(groups), size=len(groups))
        multiplicities = np.bincount(sampled, minlength=len(groups))
        weights = multiplicities[group]
        values = []
        for code in codes:
            table = np.bincount(code, weights=weights, minlength=256).reshape(16, 16)
            value = ari(table)
            if value is not None:
                values.append(value)
        if values:
            medians.append(float(np.median(values)))
    return {"status": "complete", "windows": len(rows), "answers": len({r["aid"] for r in rows}),
            "anonymous_material_groups": len(groups),
            "pairs": [{"seed_a": SEEDS[a], "seed_b": SEEDS[b], "ari": v} for (a, b), v in zip(pairs, full, strict=True)],
            "median_ari": float(np.median(valid)) if valid else None,
            "min_ari": min(valid) if valid else None, "max_ari": max(valid) if valid else None,
            "bootstrap_group_seed": 20261124, "bootstrap_repeats": 500, "bootstrap_valid": len(medians),
            "median_ari_group_bootstrap_95pct": np.quantile(medians, [.025, .975], method="linear").tolist() if medians else None}


def main():
    sm = json.loads((FROZEN / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((PROJECTION / "manifest.json").read_text(encoding="utf-8"))
    if sm["status"] != "anonymous_structure_frozen" or sm["selected_k"] != 16 or pm["dimension"] != 8192:
        raise ValueError("unexpected structure")
    if digest(PROJECTION / "manifest.json") != sm["projection_manifest_sha256"]:
        raise ValueError("projection manifest differs")
    if digest(PROJECTION / "sequence_digests.jsonl") != pm["sequence_digests_sha256"]:
        raise ValueError("projection digests differ")
    if digest(CAP / "anonymous_answers.jsonl") != sm["anonymous_answers_sha256"]:
        raise ValueError("anonymous answer list differs")
    if digest(FROZEN / "centers_k16_seed20261126.npy") != sm["selected_centers_sha256"]:
        raise ValueError("selected frozen core differs")
    if digest(FITS / "centers_k16_seed20261126.npy") != sm["selected_centers_sha256"]:
        raise ValueError("selected prior core differs")
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve unavailable")
    centers, hashes = [], {}
    for seed in SEEDS:
        path = FITS / f"centers_k16_seed{seed}.npy"
        c = np.load(path, allow_pickle=False)
        if c.shape != (16, 8192) or not np.isfinite(c).all() or not np.allclose(np.linalg.norm(c, axis=1), 1, atol=1e-3):
            raise ValueError("invalid center file: " + str(path))
        centers.append(c.astype(np.float32, copy=False))
        hashes[str(seed)] = digest(path)
    center = np.stack(centers)
    bags = [r for r in read_jsonl(CAP / "anonymous_answers.jsonl") if r["partition"] in PARTITIONS]
    if len({r["anonymous_answer_id"] for r in bags}) != len(bags):
        raise ValueError("duplicate anonymous answers")
    projection_hash = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(PROJECTION / "sequence_digests.jsonl")}
    group_partition = defaultdict(set)
    for bag in bags:
        group_partition[bag["anonymous_group_id"]].add(bag["partition"])
    if any(len(p) > 1 for p in group_partition.values()):
        raise ValueError("anonymous material group crosses evaluation partitions")
    OUT.mkdir(parents=True, exist_ok=False)
    status = OUT / "status.json"
    started = time.monotonic()
    rows, counts = defaultdict(list), defaultdict(int)
    try:
        with (OUT / "sampled_assignments.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
            for index, bag in enumerate(bags):
                if shutil.disk_usage(BASE).free < 35 * 1024**3:
                    raise RuntimeError("disk reserve reached")
                aid, length = bag["anonymous_answer_id"], bag["answer_length"]
                seq = CAP / "sequences" / aid
                metadata = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                spanfile, projfile = seq / "span_index.npz", PROJECTION / "sequences" / (aid + ".npy")
                if metadata.get("status") != "batch_reconstruction_verified" or digest(spanfile) != metadata["span_index_sha256"]:
                    raise ValueError("unverified span indices")
                if digest(projfile) != projection_hash.get(aid):
                    raise ValueError("projected gradient hash differs")
                token = np.load(projfile, mmap_mode="r", allow_pickle=False)
                if token.shape != (length, 8192) or token.dtype != np.float32:
                    raise ValueError("projected token shape differs")
                with np.load(spanfile, allow_pickle=False) as spans:
                    starts = spans["start"].astype(np.int64)
                    ends = spans["end"].astype(np.int64)
                expected = [(s, s + w) for w in range(5, min(15, length) + 1) for s in range(length - w + 1)]
                if len(starts) != len(expected) or len(ends) != len(expected) or any(
                        (int(s), int(e)) != pair for s, e, pair in zip(starts, ends, expected, strict=True)):
                    raise ValueError("span enumeration differs")
                chosen = sorted(range(len(starts)), key=lambda j: sample_hash(aid, int(starts[j]), int(ends[j])))[:4]
                for j in chosen:
                    s, e = int(starts[j]), int(ends[j])
                    vector = np.sum(token[s:e], axis=0, dtype=np.float64).astype(np.float32)
                    norm = float(np.linalg.norm(vector))
                    if not np.isfinite(vector).all() or not math.isfinite(norm) or norm == 0:
                        counts[bag["partition"] + "/invalid_windows"] += 1
                        continue
                    z = vector / norm
                    assignment = np.argmax(np.einsum("skd,d->sk", center, z), axis=1).astype(int).tolist()
                    row = {"aid": aid, "group": bag["anonymous_group_id"], "partition": bag["partition"],
                           "start": s, "end": e, "assignments": assignment}
                    rows[bag["partition"]].append(row)
                    fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                if index % 50 == 0:
                    atomic(status, {"status": "analyzing", "answers": index + 1, "total_answers": len(bags),
                                    "elapsed_seconds": round(time.monotonic() - started, 1)})
        result = {partition: summarize(rows[partition]) for partition in PARTITIONS}
        summary = {"status": "complete", "partitions": result, "counts": dict(counts),
                   "limitations": ["development and confirmation materials have already been used for exploration",
                                   "five fixed fitted centers share training data and none reached exact convergence",
                                   "confidence intervals reflect materials for fixed centers only",
                                   "remaining center files are recorded by current SHA256, not independently precommitted hashes",
                                   "only k=16 and the recorded parameter subset are analyzed; no function labels are read"]}
        atomic(OUT / "summary.json", summary)
        atomic(OUT / "manifest.json", {"status": "complete", "sample_seed": SAMPLE_SEED, "center_sha256": hashes,
               "projection_manifest_sha256": digest(PROJECTION / "manifest.json"),
               "sampled_assignments_sha256": digest(OUT / "sampled_assignments.jsonl"),
               "script_sha256": digest(Path(__file__)), "summary_sha256": digest(OUT / "summary.json"),
               "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
