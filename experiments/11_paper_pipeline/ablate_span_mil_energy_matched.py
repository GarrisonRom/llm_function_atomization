#!/usr/bin/env python3
"""Apply discovery-energy-stratified random coordinate controls to frozen MIL."""
from __future__ import annotations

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
from ablate_span_mil_coordinates import apply_model

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2"
S = BASE / "blind_structure_ari06_posthoc_v0_2"
PROJ, CLUSTER = S / "projection", S / "clusters"
MIL = BASE / "span_mil_ari06_exploratory_v0_1"
ABL = BASE / "mil_coordinate_ablation_20261123_v0_1"
MATCH = BASE / "mil_energy_matched_masks_20261123_v0_1"
OUT = BASE / "mil_energy_matched_ablation_20261123_v0_1"
CLASSES = ("produce", "judge", "choose", "change")
CFG = {"bootstrap_seed": 20261123, "bootstrap_iterations": 2000}


def main():
    m = json.loads((MATCH / "manifest.json").read_text(encoding="utf-8"))
    prev = json.loads((ABL / "manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((CLUSTER / "summary.json").read_text(encoding="utf-8"))
    pm = json.loads((PROJ / "manifest.json").read_text(encoding="utf-8"))
    centers_path = CLUSTER / f"centers_k{sm['selected_k']:02d}_seed{sm['selected_seed']}.npy"
    files = [(MATCH / "masks.npz", m["masks_sha256"]), (MATCH / "masks.json", m["description_sha256"]),
             (ABL / "per_answer.jsonl", prev["per_answer_sha256"]),
             (MIL / "span_mil_best.pt", prev["classifier_checkpoint_sha256"]),
             (centers_path, sm["selected_centers_sha256"]),
             (PROJ / "countsketch_map.npz", pm["countsketch_map_sha256"]),
             (PROJ / "sequence_digests.jsonl", pm["sequence_digests_sha256"]),
             (CLUSTER / "assignment_digests.jsonl", sm["assignment_digests_sha256"])]
    if m["status"] != "complete" or prev["status"] != "complete":
        raise ValueError("energy masks or original ablation incomplete")
    for path, expected in files:
        if digest(path) != expected:
            raise ValueError("input changed: " + str(path))
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError("insufficient GPU memory")
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve reached")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=False)
    status = OUT / "status.json"
    started = time.monotonic()
    try:
        mask_info = json.loads((MATCH / "masks.json").read_text(encoding="utf-8"))
        with np.load(MATCH / "masks.npz", allow_pickle=False) as z:
            masks = {k: torch.tensor(z[k], dtype=torch.int64, device="cuda") for k in z.files}
        with np.load(PROJ / "countsketch_map.npz", allow_pickle=False) as z:
            bucket = torch.tensor(z["bucket"], dtype=torch.int64, device="cuda")
            sign = torch.tensor(z["sign"], dtype=torch.float32, device="cuda")
        centers = torch.tensor(np.load(centers_path, allow_pickle=False), dtype=torch.float32, device="cuda")
        model = SpanMIL(32).cuda()
        model.load_state_dict(torch.load(MIL / "span_mil_best.pt", map_location="cuda", weights_only=True)["model_state"])
        model.eval()
        ph = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(PROJ / "sequence_digests.jsonl")}
        ah = {r["anonymous_answer_id"]: r["sha256"] for r in read_jsonl(CLUSTER / "assignment_digests.jsonl")}
        rows = read_jsonl(ABL / "per_answer.jsonl")
        outputs, maxerr = [], 0.0
        with (OUT / "per_answer.jsonl").open("x", encoding="utf-8", newline="\n") as f, torch.no_grad():
            for i, row in enumerate(rows):
                if shutil.disk_usage(BASE).free < 35 * 1024**3:
                    raise RuntimeError("disk reserve reached")
                aid, length = row["aid"], row["length"]
                seq = CAP / "sequences" / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                rp, ip = seq / "token_gradients.npy", seq / "span_index.npz"
                pp, ap = PROJ / "sequences" / (aid + ".npy"), CLUSTER / "anonymous_assignments" / (aid + ".npz")
                if meta["status"] != "batch_reconstruction_verified" or any((digest(rp) != meta["gradient_sha256"],
                    digest(ip) != meta["span_index_sha256"], digest(pp) != ph[aid], digest(ap) != ah[aid])):
                    raise ValueError("sequence artifact changed: " + aid)
                raw, projected = np.load(rp, mmap_mode="r", allow_pickle=False), np.load(pp, mmap_mode="r", allow_pickle=False)
                if raw.shape != (length + 1, 57344) or projected.shape != (length, 8192):
                    raise ValueError("wrong gradient shape")
                with np.load(ip, allow_pickle=False) as z, np.load(ap, allow_pickle=False) as za:
                    s = torch.tensor(z["start"].astype(np.int64), device="cuda")
                    e = torch.tensor(z["end"].astype(np.int64), device="cuda")
                    oldq = za["cluster_id"].astype(np.int64)
                x = torch.tensor(np.array(raw[:length], copy=True), device="cuda")
                p = torch.tensor(np.array(projected, copy=True), device="cuda")
                orig, q0, count = apply_model(model, p, s, e, centers, 256)
                err = float(np.max(np.abs(orig - np.asarray(row["baseline"]))))
                maxerr = max(maxerr, err)
                if err > 0.00002 or len(q0) != len(oldq) or not np.array_equal(q0, oldq):
                    raise ValueError("baseline reconstruction failed")
                den = (x.double() * x.double()).sum()
                if not bool(torch.isfinite(den)) or float(den) <= 0:
                    raise ValueError("invalid raw token gradient energy")
                y = CLASSES.index(row["operation"])
                rec = {"aid": aid, "group": row["group"], "operation": row["operation"],
                       "source": row["source"], "masks": {}}
                for name, ids in masks.items():
                    selected = x.index_select(1, ids)
                    energy = float((selected.double() * selected.double()).sum() / den)
                    block = torch.zeros_like(p)
                    block.scatter_add_(1, bucket[ids][None, :].expand(length,-1), selected * sign[ids][None,:])
                    result = apply_model(model, p - block, s, e, centers, 256)
                    if result is None:
                        rec["masks"][name] = {"status": "no_valid_span", "raw_token_energy_fraction": energy}
                    else:
                        prob, q, n = result
                        rec["masks"][name] = {"status": "ok", "probabilities": prob.tolist(),
                            "valid_spans": n, "raw_token_energy_fraction": energy,
                            "delta_true_nll": float(-math.log(max(prob[y],1e-30)) + math.log(max(orig[y],1e-30)))}
                    del selected, block
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"); f.flush()
                outputs.append(rec)
                if i % 5 == 0 or i + 1 == len(rows):
                    atomic(status, {"status": "ablating_energy_matched", "completed_answers": i + 1,
                        "total_answers": len(rows), "elapsed_seconds": round(time.monotonic()-started,1),
                        "max_baseline_probability_error": maxerr,
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated()/1024**3,3)})
        old = {r["aid"]: r for r in rows}
        summary = {"status": "complete", "answers": len(outputs), "conditions": {},
            "limits": ["energy matching is approximate and calculated on discovery gradients only",
                       "controls may overlap parent mask; see mask descriptions",
                       "the confirmation set was previously explored; no task behavior or SFT is measured"]}
        parents = sorted({d["parent"] for d in mask_info.values()})
        for parent in parents:
            keys = sorted(k for k, d in mask_info.items() if d["parent"] == parent)
            valid = [r for r in outputs if old[r["aid"]]["masks"][parent]["status"] == "ok" and
                     all(r["masks"][k]["status"] == "ok" for k in keys)]
            diffs, correctness = [], []
            for r in valid:
                b = old[r["aid"]]["masks"][parent]; y = CLASSES.index(r["operation"])
                diffs.append(b["delta_true_nll"] - np.mean([r["masks"][k]["delta_true_nll"] for k in keys]))
                correctness.append(float(np.argmax(b["probabilities"]) == y) -
                                   np.mean([float(np.argmax(r["masks"][k]["probabilities"]) == y) for k in keys]))
            item = {"paired_answers": len(valid), "excluded_answers": len(outputs)-len(valid),
                "nll_block_minus_random": group_bootstrap(diffs, [r["group"] for r in valid], CFG),
                "accuracy_block_minus_random": group_bootstrap(correctness, [r["group"] for r in valid], CFG),
                "controls": {}}
            for key in keys:
                y = np.asarray([CLASSES.index(r["operation"]) for r in valid], dtype=np.int64)
                probs = np.asarray([r["masks"][key]["probabilities"] for r in valid])
                item["controls"][key] = {"classification": metric(y, probs, CLASSES, 10),
                    "energy_group_mean": group_bootstrap([r["masks"][key]["raw_token_energy_fraction"] for r in valid],
                                                          [r["group"] for r in valid], CFG),
                    "mask_details": mask_info[key]}
            summary["conditions"][parent] = item
        atomic(OUT / "summary.json", summary)
        atomic(OUT / "manifest.json", {"status": "complete", "script_sha256": digest(Path(__file__)),
            "mask_manifest_sha256": digest(MATCH / "manifest.json"), "previous_ablation_sha256": digest(ABL / "manifest.json"),
            "per_answer_sha256": digest(OUT / "per_answer.jsonl"), "summary_sha256": digest(OUT / "summary.json")})
        atomic(status, {"status": "complete", "completed_answers": len(outputs), "elapsed_seconds": round(time.monotonic()-started,1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic()-started,1)})
        raise


if __name__ == "__main__":
    main()
