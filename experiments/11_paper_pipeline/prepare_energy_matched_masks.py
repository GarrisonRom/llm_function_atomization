#!/usr/bin/env python3
"""Create magnitude-stratified random masks using discovery gradients only."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from classify_answer_bags import atomic
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2"
ABL = BASE / "mil_coordinate_ablation_20261123_v0_1"
OUT = BASE / "mil_energy_matched_masks_20261123_v0_1"
SEEDS = (20261124, 20261125)
BINS = 32


def main():
    cap_status = json.loads((CAP / "status.json").read_text(encoding="utf-8"))
    ablation_manifest = json.loads((ABL / "manifest.json").read_text(encoding="utf-8"))
    if cap_status["status"] != "complete" or ablation_manifest["status"] != "complete":
        raise ValueError("complete gradient capture and previous ablation required")
    if digest(CAP / "anonymous_answers.jsonl") != cap_status["anonymous_answers_sha256"]:
        raise ValueError("anonymous answers changed")
    if digest(ABL / "coordinate_masks.npz") != ablation_manifest["masks_sha256"]:
        raise ValueError("coordinate masks changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve reached")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(2)
    rows = [r for r in read_jsonl(CAP / "anonymous_answers.jsonl") if r["partition"] == "gradient_discovery"]
    rows.sort(key=lambda r: r["anonymous_answer_id"])
    if not rows or len({r["anonymous_answer_id"] for r in rows}) != len(rows):
        raise ValueError("discovery set empty or duplicate")
    groups = Counter(r["anonymous_group_id"] for r in rows)
    OUT.mkdir(exist_ok=False)
    status = OUT / "status.json"
    started = time.monotonic()
    try:
        energy = torch.zeros(57344, dtype=torch.float64, device="cuda")
        with torch.no_grad():
            for i, row in enumerate(rows):
                seq = CAP / "sequences" / row["anonymous_answer_id"]
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                path = seq / "token_gradients.npy"
                if meta["status"] != "batch_reconstruction_verified" or digest(path) != meta["gradient_sha256"]:
                    raise ValueError("unverified or changed raw token gradient")
                a = np.load(path, mmap_mode="r", allow_pickle=False)
                length = row["answer_length"]
                if a.shape != (length + 1, 57344):
                    raise ValueError("unexpected shape")
                g = torch.tensor(np.array(a[:length], copy=True), dtype=torch.float32, device="cuda")
                sq = (g.double() * g.double()).sum(dim=0)
                den = sq.sum()
                if not bool(torch.isfinite(sq).all()) or float(den) <= 0:
                    raise ValueError("invalid discovery energy")
                energy += sq / den / (len(groups) * groups[row["anonymous_group_id"]])
                if i % 20 == 0 or i + 1 == len(rows):
                    atomic(status, {"status": "discovery_energy", "completed_answers": i + 1,
                        "total_answers": len(rows), "material_groups": len(groups),
                        "elapsed_seconds": round(time.monotonic()-started, 1),
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated()/1024**3, 3)})
        v = energy.cpu().numpy()
        if not np.isclose(v.sum(), 1, atol=1e-7):
            raise ValueError("energy weights do not sum to one")
        np.save(OUT / "discovery_coordinate_energy.npy", v)
        # Equal-rank bins; ties use the global coordinate index.
        order = np.lexsort((np.arange(len(v)), v))
        bin_of = np.empty(len(v), dtype=np.int32)
        bin_of[order] = np.arange(len(v)) * BINS // len(v)
        np.save(OUT / "coordinate_bin.npy", bin_of)
        info = json.loads((ABL / "masks.json").read_text(encoding="utf-8"))
        with np.load(ABL / "coordinate_masks.npz", allow_pickle=False) as old:
            parents = {n: old[n].astype(np.int64) for n, value in info.items() if value["kind"] == "parameter_block"}
        masks, descriptions = {}, {}
        for name, parent in sorted(parents.items()):
            for seed in SEEDS:
                selected = []
                for b in range(BINS):
                    pool = np.flatnonzero(bin_of == b).tolist()
                    number = int(np.count_nonzero(bin_of[parent] == b))
                    def rank(j):
                        return (hashlib.sha256(f"{seed}|{name}|{b}|{j}".encode("utf-8")).digest(), j)
                    selected.extend(sorted(pool, key=rank)[:number])
                selected = np.asarray(sorted(selected), dtype=np.int64)
                if len(selected) != len(parent) or len(set(selected.tolist())) != len(parent):
                    raise ValueError("size-matched mask creation failed")
                tag = name + "__energy_random_" + str(seed)
                masks[tag] = selected
                descriptions[tag] = {"parent": name, "seed": seed, "size": len(selected),
                    "overlap_with_parent": int(np.intersect1d(selected, parent).size),
                    "parent_discovery_energy": float(v[parent].sum()),
                    "mask_discovery_energy": float(v[selected].sum()),
                    "bin_count": BINS, "may_overlap_parent": True}
        np.savez_compressed(OUT / "masks.npz", **masks)
        atomic(OUT / "masks.json", descriptions)
        atomic(OUT / "manifest.json", {"status": "complete", "discovery_answers": len(rows),
            "discovery_groups": len(groups), "anonymous_answers_sha256": digest(CAP / "anonymous_answers.jsonl"),
            "original_masks_sha256": digest(ABL / "coordinate_masks.npz"), "script_sha256": digest(Path(__file__)),
            "coordinate_energy_sha256": digest(OUT / "discovery_coordinate_energy.npy"),
            "bin_sha256": digest(OUT / "coordinate_bin.npy"), "masks_sha256": digest(OUT / "masks.npz"),
            "description_sha256": digest(OUT / "masks.json"),
            "label_visibility": "no function labels or confirmation gradients read to construct masks",
            "limitations": ["energy is discovery-set average, not guaranteed matched for each confirmation answer",
                "same energy bins and coordinate counts do not guarantee matching layer/module distributions",
                "random masks may overlap parent, restricting separability"]})
        atomic(status, {"status": "complete", "completed_answers": len(rows), "elapsed_seconds": round(time.monotonic()-started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic()-started, 1)})
        raise


if __name__ == "__main__":
    main()
