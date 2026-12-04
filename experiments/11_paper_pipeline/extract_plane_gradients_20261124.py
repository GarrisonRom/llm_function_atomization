#!/usr/bin/env python3
"""Save the exact 8192-D span vectors underlying the existing 3-D figure."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
PROJECTION = BASE / "blind_structure_ari06_posthoc_v0_2/projection"
STABILITY = BASE / "structure_stability_holdout_20261124_v1"
SPHERE = ROOT / "outputs/figures/spherical_span_structure_20261124_v1/extracted"
OUT = ROOT / "outputs/figures/gradient_plane_views_20261124_v1/extracted"
SAMPLE_SEED = "sphere-explainer-20261124-v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(r):
    value = f"{SAMPLE_SEED}|{r['aid']}|{r['start']}|{r['end']}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest(), r["start"], r["end"]


def main():
    sm = json.loads((SPHERE / "manifest.json").read_text(encoding="utf-8"))
    stable = json.loads((STABILITY / "manifest.json").read_text(encoding="utf-8"))
    pm = json.loads((PROJECTION / "manifest.json").read_text(encoding="utf-8"))
    samples = STABILITY / "sampled_assignments.jsonl"
    digests = PROJECTION / "sequence_digests.jsonl"
    if (digest(samples) != stable["sampled_assignments_sha256"] or
        digest(PROJECTION / "manifest.json") != stable["projection_manifest_sha256"] or
        digest(digests) != pm["sequence_digests_sha256"] or
        digest(SPHERE / "sphere_data.npz") != sm["outputs"]["sphere_data.npz"] or
        digest(SPHERE / "points.csv") != sm["outputs"]["points.csv"]):
        raise ValueError("existing figure inputs do not match recorded hashes")
    groups = defaultdict(list)
    with samples.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups[row["aid"]].append(row)
    selected = [min(rows, key=key) for aid, rows in sorted(groups.items())]
    with (SPHERE / "points.csv").open(encoding="utf-8", newline="") as f:
        prior = list(csv.DictReader(f))
    if len(selected) != 2400 or len(prior) != len(selected):
        raise ValueError("unexpected count")
    checksums = {}
    with digests.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            checksums[r["anonymous_answer_id"]] = r["sha256"]
    vectors = np.empty((len(selected), 8192), dtype=np.float32)
    clusters = np.empty(len(selected), dtype=np.int64)
    for i, (r, p) in enumerate(zip(selected, prior, strict=True)):
        if (r["aid"] != p["anonymous_answer_id"] or int(r["start"]) != int(p["start"]) or
            int(r["end"]) != int(p["end"]) or int(r["assignments"][4]) != int(p["cluster_id"])):
            raise ValueError("sphere and plane selections differ")
        path = PROJECTION / "sequences" / (r["aid"] + ".npy")
        if digest(path) != checksums[r["aid"]]:
            raise ValueError("token projection differs from recorded hash")
        token = np.load(path, mmap_mode="r", allow_pickle=False)
        s, e = int(r["start"]), int(r["end"])
        if token.ndim != 2 or token.shape[1] != 8192 or not 0 <= s < e <= len(token) or not 5 <= e-s <= 15:
            raise ValueError("invalid candidate span")
        g = np.sum(token[s:e], axis=0, dtype=np.float64).astype(np.float32)
        n = float(np.linalg.norm(g))
        if n == 0 or not np.isfinite(n):
            raise ValueError("zero or invalid span gradient")
        vectors[i] = g / n
        clusters[i] = r["assignments"][4]
        if (i + 1) % 300 == 0:
            print(f"verified {i+1}/2400", flush=True)
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / "vectors.npy").open("xb") as f:
        np.save(f, vectors, allow_pickle=False)
    with (OUT / "cluster_ids.npy").open("xb") as f:
        np.save(f, clusters, allow_pickle=False)
    result = {"status": "complete_same_spans_as_3d_figure", "rows": len(vectors), "dimensions": 8192,
              "description": "8192-D CountSketch span sums normalized to unit direction; exact same ordered answers/spans/cluster IDs as 3D figure",
              "sphere_manifest_sha256": digest(SPHERE / "manifest.json"),
              "sphere_point_index_sha256": digest(SPHERE / "points.csv"),
              "projection_manifest_sha256": digest(PROJECTION / "manifest.json"),
              "sampled_assignments_sha256": digest(samples), "script_sha256": digest(Path(__file__)),
              "vectors_sha256": digest(OUT / "vectors.npy"), "cluster_ids_sha256": digest(OUT / "cluster_ids.npy"),
              "limits": sm["limitations"]}
    (OUT / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
