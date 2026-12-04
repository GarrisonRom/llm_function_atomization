#!/usr/bin/env python3
"""Extract a label-blind 3D view of previously captured SFT span gradients.

Run on the server with BLAS limited to one thread. This only reads frozen
artifacts; it does not access the GPU, fit a new cluster, or update a model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
STABILITY = BASE / "structure_stability_holdout_20261124_v1"
STRUCTURE = BASE / "blind_structure_ari06_posthoc_v0_2"
PROJECTION = STRUCTURE / "projection"
CLUSTERS = STRUCTURE / "clusters"
OUT = ROOT / "outputs/figures/spherical_span_structure_20261124_v1/extracted"
SAMPLE_SEED = "sphere-explainer-20261124-v1"
PAIR_SEED = 20261124
PAIR_DRAWS = 10000


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def key(row):
    raw = f"{SAMPLE_SEED}|{row['aid']}|{row['start']}|{row['end']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), row["start"], row["end"]


def main():
    sm = json.loads((CLUSTERS / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((PROJECTION / "manifest.json").read_text(encoding="utf-8"))
    stable = json.loads((STABILITY / "manifest.json").read_text(encoding="utf-8"))
    centers_path = CLUSTERS / "centers_k16_seed20261126.npy"
    sample_path = STABILITY / "sampled_assignments.jsonl"
    sequence_digests = PROJECTION / "sequence_digests.jsonl"
    if (sm["selected_k"] != 16 or sm["selected_seed"] != 20261126 or
            digest(centers_path) != sm["selected_centers_sha256"] or
            digest(sample_path) != stable["sampled_assignments_sha256"] or
            digest(PROJECTION / "manifest.json") != stable["projection_manifest_sha256"] or
            digest(sequence_digests) != pm["sequence_digests_sha256"]):
        raise ValueError("frozen input artifacts failed consistency checks")
    centers = np.load(centers_path, allow_pickle=False).astype(np.float64)
    if centers.shape != (16, 8192) or not np.isfinite(centers).all():
        raise ValueError("invalid centers")
    center_norm = np.linalg.norm(centers, axis=1)
    if not np.allclose(center_norm, 1, atol=1e-3):
        raise ValueError("centers are not unit vectors")
    centers = centers / center_norm[:, None]
    # SVD is uncentered: the 3 axes maximize the squared projection energy
    # of the 16 frozen centers. Sign fixing removes the trivial SVD sign flip.
    _, singular, vt = np.linalg.svd(centers, full_matrices=False)
    basis = vt[:3].copy()
    for axis in range(3):
        max_pos = int(np.argmax(np.abs(basis[axis])))
        if basis[axis, max_pos] < 0:
            basis[axis] *= -1
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8):
        raise ValueError("basis is not orthonormal")

    # The previous diagnostic had at most four hashed windows per answer.
    # This independent deterministic hash picks one of those without labels.
    by_answer = defaultdict(list)
    for row in read_jsonl(sample_path):
        if row["partition"] not in ("gradient_development", "gradient_confirmation"):
            raise ValueError("unexpected partition")
        if not 5 <= row["end"] - row["start"] <= 15 or len(row["assignments"]) != 5:
            raise ValueError("invalid saved candidate")
        by_answer[row["aid"]].append(row)
    selected = [min(rows, key=key) for aid, rows in sorted(by_answer.items())]
    hashes = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(sequence_digests)}
    if len(selected) != 2400 or any(r["aid"] not in hashes for r in selected):
        raise ValueError("unexpected answer count or missing projection digest")
    OUT.mkdir(parents=True, exist_ok=False)
    vectors = np.empty((len(selected), 8192), dtype=np.float32)
    for i, row in enumerate(selected):
        path = PROJECTION / "sequences" / (row["aid"] + ".npy")
        if digest(path) != hashes[row["aid"]]:
            raise ValueError("projected token data changed: " + row["aid"])
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
        s, e = int(row["start"]), int(row["end"])
        if tokens.ndim != 2 or tokens.shape[1] != 8192 or not 0 <= s < e <= tokens.shape[0]:
            raise ValueError("invalid token projection shape or bounds")
        vector = np.sum(tokens[s:e], axis=0, dtype=np.float64).astype(np.float32)
        n = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all() or not np.isfinite(n) or n == 0:
            raise ValueError("invalid span vector")
        z = vector / n
        # The fifth stored assignment corresponds to seed 20261126.
        scores = centers @ z.astype(np.float64)
        assigned = int(row["assignments"][4])
        if int(np.argmax(scores)) != assigned:
            raise ValueError("recomputed center differs from saved assignment")
        vectors[i] = z
        if (i + 1) % 300 == 0:
            print(json.dumps({"verified_answers": i + 1, "total": len(selected)}), flush=True)
    coords = vectors.astype(np.float64) @ basis.T
    norm3 = np.linalg.norm(coords, axis=1)
    if not np.isfinite(coords).all() or np.any(norm3 <= 1e-12):
        raise ValueError("zero or nonfinite 3D projection")
    unit3 = coords / norm3[:, None]
    center3 = centers @ basis.T
    center3 = center3 / np.linalg.norm(center3, axis=1)[:, None]
    np.savez_compressed(OUT / "sphere_data.npz", points_3d=unit3.astype(np.float32),
        cluster_ids=np.asarray([r["assignments"][4] for r in selected], dtype=np.int64),
        centers_3d=center3.astype(np.float32), centers_cosine=(centers @ centers.T).astype(np.float32),
        retained_energy=norm3**2)
    with (OUT / "points.csv").open("x", encoding="utf-8", newline="") as f:
        fields = ["anonymous_answer_id", "anonymous_material_group", "partition", "start", "end",
                  "cluster_id", "x", "y", "z", "retained_energy"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, xyz, energy in zip(selected, unit3, norm3**2, strict=True):
            writer.writerow({"anonymous_answer_id": row["aid"], "anonymous_material_group": row["group"],
                "partition": row["partition"], "start": row["start"], "end": row["end"],
                "cluster_id": row["assignments"][4], "x": repr(float(xyz[0])), "y": repr(float(xyz[1])),
                "z": repr(float(xyz[2])), "retained_energy": repr(float(energy))})
    # Descriptive fidelity audit on random pairs of displayed answer vectors.
    rng = np.random.Generator(np.random.PCG64(PAIR_SEED))
    pairs = rng.integers(0, len(selected), size=(PAIR_DRAWS, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    high, low = [], []
    for offset in range(0, len(pairs), 100):
        p = pairs[offset:offset+100]
        high.extend(np.einsum("ij,ij->i", vectors[p[:, 0]], vectors[p[:, 1]]).astype(np.float64).tolist())
        low.extend(np.einsum("ij,ij->i", unit3[p[:, 0]], unit3[p[:, 1]]).tolist())
    high, low = np.asarray(high), np.asarray(low)
    error = np.abs(high - low)
    summary = {"status": "complete_exploratory_label_blind_visualization_data",
        "created_utc": datetime.now(timezone.utc).isoformat(), "sample_seed": SAMPLE_SEED,
        "selection": "one hash-ranked span per answer from the prior four-per-answer stability sample",
        "points": len(selected), "answers": len(selected),
        "material_groups": len({r["group"] for r in selected}),
        "partitions": dict(Counter(r["partition"] for r in selected)),
        "cluster_counts": dict(sorted(Counter(str(r["assignments"][4]) for r in selected).items(), key=lambda x: int(x[0]))),
        "svd_kind": "uncentered SVD of 16 normalized frozen 8192-D centers",
        "center_energy_retained_by_3d_basis": float(np.sum(singular[:3]**2) / np.sum(singular**2)),
        "point_retained_energy_quantiles_10_50_90": np.quantile(norm3**2, [0.1, 0.5, 0.9]).tolist(),
        "cosine_fidelity_random_pairs": {"seed": PAIR_SEED, "draws_before_self_exclusion": PAIR_DRAWS,
            "pairs_after_self_exclusion": len(pairs), "pearson_correlation": float(np.corrcoef(high, low)[0, 1]),
            "absolute_error_median": float(np.median(error)), "absolute_error_p90": float(np.quantile(error, .9))},
        "inputs": {"selected_centers_sha256": digest(centers_path), "stability_manifest_sha256": digest(STABILITY / "manifest.json"),
            "sampled_assignments_sha256": digest(sample_path), "projection_manifest_sha256": digest(PROJECTION / "manifest.json"),
            "sequence_digests_sha256": digest(sequence_digests), "script_sha256": digest(Path(__file__))},
        "outputs": {"points.csv": digest(OUT / "points.csv"), "sphere_data.npz": digest(OUT / "sphere_data.npz")},
        "limitations": ["Upstream data were label balanced, but this extraction reads no function labels.",
            "The 3D basis is selected from centers, not optimized for pointwise pairwise distance.",
            "Renormalizing projected vectors to a sphere further distorts distances and angles.",
            "K=16 was selected post hoc and the fitted run did not strictly converge in 50 iterations.",
            "Existing development and confirmation partitions have already been explored; this is not independent validation.",
            "One span per answer is sampled from a prior limited candidate sample, not all possible spans."]}
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
