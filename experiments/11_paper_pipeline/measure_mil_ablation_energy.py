#!/usr/bin/env python3
"""Measure removed-gradient energy in the same fixed-classifier ablation."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from classify_answer_bags import atomic, group_bootstrap
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
ABL = BASE / "mil_coordinate_ablation_20261123_v0_1"
OUT = BASE / "mil_ablation_energy_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2/sequences"
PROJ = BASE / "blind_structure_ari06_posthoc_v0_2/projection"
CFG = {"bootstrap_seed": 20261123, "bootstrap_iterations": 2000}


def main():
    manifest = json.loads((ABL / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or digest(ABL / "per_answer.jsonl") != manifest["per_answer_sha256"]:
        raise ValueError("completed ablation required")
    if digest(ABL / "coordinate_masks.npz") != manifest["masks_sha256"]:
        raise ValueError("coordinate masks changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve reached")
    OUT.mkdir(exist_ok=False)
    status = OUT / "status.json"
    started = time.monotonic()
    try:
        with np.load(ABL / "coordinate_masks.npz", allow_pickle=False) as z:
            masks = {name: torch.tensor(z[name], dtype=torch.int64, device="cuda") for name in z.files}
        with np.load(PROJ / "countsketch_map.npz", allow_pickle=False) as z:
            bucket = torch.tensor(z["bucket"], dtype=torch.int64, device="cuda")
            sign = torch.tensor(z["sign"], dtype=torch.float32, device="cuda")
        projection_manifest = json.loads((PROJ / "manifest.json").read_text(encoding="utf-8"))
        if digest(PROJ / "countsketch_map.npz") != projection_manifest["countsketch_map_sha256"]:
            raise ValueError("CountSketch map changed")
        ph = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(PROJ / "sequence_digests.jsonl")}
        rows = read_jsonl(ABL / "per_answer.jsonl")
        results = []
        with (OUT / "per_answer.jsonl").open("x", encoding="utf-8", newline="\n") as f, torch.no_grad():
            for idx, row in enumerate(rows):
                aid, length = row["aid"], row["length"]
                seq = CAP / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                rp, pp, ip = seq / "token_gradients.npy", PROJ / "sequences" / (aid + ".npy"), seq / "span_index.npz"
                if digest(rp) != meta["gradient_sha256"] or digest(pp) != ph[aid] or digest(ip) != meta["span_index_sha256"]:
                    raise ValueError("changed sequence artifact " + aid)
                raw = np.load(rp, mmap_mode="r", allow_pickle=False)
                proj = np.load(pp, mmap_mode="r", allow_pickle=False)
                if raw.shape != (length + 1, 57344) or proj.shape != (length, 8192):
                    raise ValueError("unexpected gradient shape")
                with np.load(ip, allow_pickle=False) as z:
                    s = torch.tensor(z["start"].astype(np.int64), device="cuda")
                    e = torch.tensor(z["end"].astype(np.int64), device="cuda")
                x = torch.tensor(np.array(raw[:length], copy=True), device="cuda")
                p = torch.tensor(np.array(proj, copy=True), device="cuda")
                prefix = torch.cat((torch.zeros((1,8192), dtype=torch.float64, device="cuda"),
                                    p.cumsum(0, dtype=torch.float64)), dim=0)
                den = torch.empty(len(s), dtype=torch.float32, device="cuda")
                for k in range(0, len(s), 256):
                    v = (prefix[e[k:k+256]] - prefix[s[k:k+256]]).float()
                    den[k:k+256] = (v * v).sum(dim=1)
                if bool((~torch.isfinite(den) | (den <= 0)).any()):
                    raise ValueError("original window energy zero or nonfinite")
                counts = torch.bincount(e-s-5, minlength=11)
                beta = 1.0 / ((counts > 0).sum() * counts[e-s-5].float())
                raw_den = (x.double() * x.double()).sum()
                if not bool(torch.isfinite(raw_den)) or float(raw_den) <= 0:
                    raise ValueError("raw token gradient energy invalid")
                rec = {"aid": aid, "group": row["group"], "operation": row["operation"],
                       "source": row["source"], "masks": {}}
                for name, ids in masks.items():
                    selected = x.index_select(1, ids)
                    raw_num = (selected.double() * selected.double()).sum()
                    block = torch.zeros_like(p)
                    block.scatter_add_(1, bucket[ids][None, :].expand(length,-1), selected * sign[ids][None,:])
                    pref = torch.cat((torch.zeros((1,8192), dtype=torch.float64, device="cuda"),
                                      block.cumsum(0, dtype=torch.float64)), dim=0)
                    value = torch.zeros((), dtype=torch.float64, device="cuda")
                    for k in range(0, len(s), 256):
                        v = (pref[e[k:k+256]] - pref[s[k:k+256]]).float()
                        ratio = (v*v).sum(dim=1) / den[k:k+256]
                        value += (beta[k:k+256].double() * ratio.double()).sum()
                    vals = {"raw_token_energy_fraction": float(raw_num / raw_den),
                            "projected_span_relative_energy": float(value)}
                    if not all(np.isfinite(v) for v in vals.values()):
                        raise ValueError("nonfinite energy result")
                    rec["masks"][name] = vals
                    del selected, block, pref
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"); f.flush()
                results.append(rec)
                if idx % 5 == 0 or idx + 1 == len(rows):
                    atomic(status, {"status": "measuring", "completed_answers": idx + 1, "total_answers": len(rows),
                        "elapsed_seconds": round(time.monotonic()-started, 1),
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated()/1024**3, 3)})
        summary = {"status": "complete", "answers": len(results), "by_mask": {},
            "definitions": {"raw_token_energy_fraction": "sum_t,p_in_B g[t,p]^2 / sum_t,p g[t,p]^2, excluding EOS",
                "projected_span_relative_energy": "length-balanced mean over all spans of ||C(G_span restricted to B)||² / ||C G_span||²; may exceed one because of projection cancellation"},
            "limits": ["energy is magnitude, not classification contribution or causal neuron", "projected ratio is not an additive share"]}
        for name in masks:
            summary["by_mask"][name] = {}
            for field in ("raw_token_energy_fraction", "projected_span_relative_energy"):
                summary["by_mask"][name][field] = group_bootstrap([r["masks"][name][field] for r in results],
                                                                  [r["group"] for r in results], CFG)
        atomic(OUT / "summary.json", summary)
        atomic(OUT / "manifest.json", {"status": "complete", "input_ablation_manifest_sha256": digest(ABL / "manifest.json"),
            "script_sha256": digest(Path(__file__)), "summary_sha256": digest(OUT / "summary.json"),
            "per_answer_sha256": digest(OUT / "per_answer.jsonl"), "torch_version": torch.__version__})
        atomic(status, {"status": "complete", "completed_answers": len(rows), "elapsed_seconds": round(time.monotonic()-started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic()-started, 1)})
        raise


if __name__ == "__main__":
    main()
