#!/usr/bin/env python3
"""Label-blind material resampling and source/language holdout diagnostics.

Source and declared-language fields are used only to construct splits. Function
labels are never read or passed into fitting, distance, or cluster assignment.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from cluster_anonymous_spans import digest, keyhash, prepare_windows
from recheck_anonymous_structure_multiseed_20261124 import agreement, atomic, fit

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAPTURE = BASE / "gradient_capture/capture_fp32_v0_2"
PROJECTION = BASE / "blind_structure_ari06_posthoc_v0_2/projection"
PRIVATE = BASE / "gradient_capture/plan/private_selection.jsonl"
CONFIG = ROOT / "configs/training/paper_pipeline_structure_20261123.json"
PRIOR = BASE / "anonymous_structure_k_multiseed_20261124_v1"
OUT = BASE / "anonymous_structure_holdouts_20261124_v1"
BASELINE_SEED = 20261128
RESAMPLE_SEEDS = tuple(range(20261140, 20261150))
SAMPLE_FRAC = .8
EVAL_SALT = "anonymous-holdout-eval-20261124-v1"
MEMORY_FRACTION = .30


def declared_language(value):
    value = str(value or "").strip().lower()
    if value in ("en", "english"):
        return "english_declared"
    if value in ("zh", "zh-cn", "zh-tw", "chinese"):
        return "chinese_declared"
    return "other_or_unknown"


def evaluate(reference, candidate, vectors, meta, group_by_answer, keep_answers=None):
    picked = {}
    for i, m in enumerate(meta):
        aid, s, e = m["answer"], m["start"], m["end"]
        if keep_answers is not None and aid not in keep_answers:
            continue
        group = group_by_answer[aid]
        key = (keyhash(EVAL_SALT, aid, s, e), aid, s, e)
        if group not in picked or key < picked[group][0]:
            picked[group] = (key, i)
    idx = np.asarray([picked[g][1] for g in sorted(picked)], dtype=np.int64)
    if not len(idx):
        return {"material_groups": 0, "ari": None, "nmi": None}
    val = vectors[idx]
    aa, bb = np.argmax(val @ reference.T, axis=1), np.argmax(val @ candidate.T, axis=1)
    ari, nmi = agreement(aa, bb)
    return {"material_groups": len(idx), "ari": ari, "nmi": nmi}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status = OUT / "status.json"
    try:
        atomic(status, {"status": "verifying_and_preparing", "elapsed_seconds": 0})
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        pm = json.loads((PROJECTION / "manifest.json").read_text(encoding="utf-8"))
        prior = json.loads((PRIOR / "input_manifest.json").read_text(encoding="utf-8"))
        base_run = json.loads((PRIOR / f"run_k16_seed{BASELINE_SEED}.json").read_text(encoding="utf-8"))
        center_path = PRIOR / f"centers_k16_seed{BASELINE_SEED}.npy"
        if (digest(center_path) != base_run["center_sha256"] or
            digest(PROJECTION / "manifest.json") != prior["projection_manifest_sha256"] or
            digest(CONFIG) != prior["config_sha256"] or
            digest(CAPTURE / "anonymous_answers.jsonl") != prior["anonymous_answers_sha256"]):
            raise ValueError("baseline and anonymous inputs do not match")
        capture_meta = json.loads((CAPTURE / "provenance.json").read_text(encoding="utf-8"))
        if digest(PRIVATE) != capture_meta["selection_sha256"]:
            raise ValueError("private split metadata changed")
        bags = [json.loads(x) for x in (CAPTURE / "anonymous_answers.jsonl").open(encoding="utf-8")]
        if any(set(b) != {"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"} for b in bags):
            raise ValueError("anonymous bag has unexpected fields")
        # Do not retrieve operation, target, text, or any function label.
        metadata = {}
        with PRIVATE.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                aid = r["anonymous_answer_id"]
                if aid in metadata:
                    raise ValueError("duplicate anonymous ID in split metadata")
                metadata[aid] = {"source": str(r.get("source_dataset") or "unknown"),
                                 "language": declared_language(r.get("language"))}
        if set(metadata) != {b["anonymous_answer_id"] for b in bags}:
            raise ValueError("anonymous IDs do not align with split metadata")
        group_by_answer = {b["anonymous_answer_id"]: b["anonymous_group_id"] for b in bags}
        group_parts = defaultdict(set)
        for b in bags:
            group_parts[b["anonymous_group_id"]].add(b["partition"])
        if any(len(v) != 1 for v in group_parts.values()):
            raise ValueError("material group crosses gradient partitions")
        reference = np.load(center_path, allow_pickle=False)
        if reference.shape != (16, 8192) or not np.isfinite(reference).all():
            raise ValueError("invalid frozen reference centers")
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024**3:
            raise RuntimeError("less than 12 GiB free GPU memory")
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        train, train_meta, weights, train_info = prepare_windows(bags, CAPTURE, PROJECTION, cfg, "gradient_discovery")
        dev, dev_meta, _, dev_info = prepare_windows(bags, CAPTURE, PROJECTION, cfg, "gradient_development")
        if len(train_meta) != prior["train_windows"] or len(dev_meta) != prior["development_windows"]:
            raise ValueError("window sampling no longer matches baseline")
        train_groups = np.asarray([group_by_answer[m["answer"]] for m in train_meta])
        discovery_groups = sorted(set(train_groups.tolist()))
        discovery_answers = {m["answer"] for m in train_meta}
        dev_answers = {m["answer"] for m in dev_meta}
        source_counts = Counter(metadata[a]["source"] for a in discovery_answers)
        dev_source_groups = defaultdict(set)
        dev_lang_groups = defaultdict(set)
        for aid in dev_answers:
            dev_source_groups[metadata[aid]["source"]].add(group_by_answer[aid])
            dev_lang_groups[metadata[aid]["language"]].add(group_by_answer[aid])
        sources = [s for s, n in sorted(source_counts.items(), key=lambda x: (-x[1], x[0]))
                   if n >= 20 and len(dev_source_groups[s]) >= 20][:5]
        languages = [s for s in ("english_declared", "chinese_declared") if len(dev_lang_groups[s]) >= 20]
        scenarios = []
        for seed in RESAMPLE_SEEDS:
            rng = np.random.Generator(np.random.PCG64(seed))
            n = max(1, int(np.floor(SAMPLE_FRAC * len(discovery_groups))))
            kept = set(np.asarray(discovery_groups)[np.sort(rng.choice(len(discovery_groups), n, replace=False))].tolist())
            scenarios.append({"kind": "material_subsample_80pct", "value": str(seed),
                              "keep_groups": kept, "evaluate_answers": None})
        for source in sources:
            excluded_groups = {group_by_answer[a] for a in discovery_answers if metadata[a]["source"] == source}
            scenarios.append({"kind": "leave_source_out", "value": source,
                              "keep_groups": set(discovery_groups) - excluded_groups,
                              "evaluate_answers": {a for a in dev_answers if metadata[a]["source"] == source}})
        for language in languages:
            excluded_groups = {group_by_answer[a] for a in discovery_answers if metadata[a]["language"] == language}
            scenarios.append({"kind": "leave_declared_language_out", "value": language,
                              "keep_groups": set(discovery_groups) - excluded_groups,
                              "evaluate_answers": {a for a in dev_answers if metadata[a]["language"] == language}})
        inventory = {"baseline_seed": BASELINE_SEED, "baseline_converged": base_run["converged"],
            "baseline_center_sha256": digest(center_path), "prior_input_manifest_sha256": digest(PRIOR / "input_manifest.json"),
            "private_selection_sha256": digest(PRIVATE), "script_sha256": digest(Path(__file__)),
            "train_answers": len(discovery_answers), "train_material_groups": len(discovery_groups),
            "development_answers": len(dev_answers), "source_train_answer_counts": dict(source_counts),
            "source_dev_group_counts": {k:len(v) for k,v in dev_source_groups.items()},
            "language_dev_group_counts": {k:len(v) for k,v in dev_lang_groups.items()},
            "scenarios": [{"kind":s["kind"],"value":s["value"],"train_groups":len(s["keep_groups"])} for s in scenarios],
            "data_policy": "split metadata only; no operation labels, inputs, targets, or text passed to fitting",
            "language_rule": "only explicit en/english and zh/zh-cn/zh-tw/chinese; all programming languages and missing values other_or_unknown",
            "limitations": ["source and language may be confounded with operation, task family, content and template",
                            "previously explored development material; group IDs may miss cross-group near duplicates",
                            "fixed warm checkpoint, selected LoRA coordinates, 8192-D projection and one initialization",
                            "split source labels may be inconsistent dataset aliases"]}
        atomic(OUT / "input_manifest.json", inventory)
        all_rows = []
        for i, s in enumerate(scenarios):
            mask = np.isin(train_groups, list(s["keep_groups"]))
            indexes = np.flatnonzero(mask)
            if len(indexes) < 16 or not s["keep_groups"]:
                raise ValueError("insufficient training groups for holdout")
            local = train[indexes]
            local_meta = [train_meta[j] for j in indexes]
            local_weights = weights[indexes].copy()
            if not np.isfinite(local_weights).all() or float(local_weights.sum()) <= 0:
                raise ValueError("invalid subset weights")
            local_weights /= local_weights.sum()
            x = torch.tensor(local, device="cuda")
            wt = torch.tensor(local_weights, device="cuda")
            def progress(it):
                atomic(status, {"status": "fitting", "scenario": s["kind"], "value": s["value"],
                    "iteration": it, "completed": i, "total": len(scenarios),
                    "elapsed_seconds": round(time.monotonic() - started, 1)})
            progress(0)
            centers, info = fit(x, wt, local_meta, 16, BASELINE_SEED, progress)
            c = centers.cpu().numpy()
            similarity = reference @ c.T
            a, b = linear_sum_assignment(-similarity)
            row = {"kind": s["kind"], "value": s["value"], "training_material_groups": len(s["keep_groups"]),
                   "training_windows": len(indexes), "fit": info,
                   "matched_center_cosine_mean": float(np.mean(similarity[a,b])),
                   "matched_center_cosines": similarity[a,b].tolist(),
                   "matching_pairs": list(map(list, zip(a.tolist(),b.tolist()))),
                   "all_development": evaluate(reference, c, dev, dev_meta, group_by_answer),
                   "heldout_stratum": None if s["evaluate_answers"] is None else
                       evaluate(reference, c, dev, dev_meta, group_by_answer, s["evaluate_answers"])}
            np.save(OUT / f"centers_{i:02d}.npy", c)
            row["centers_sha256"] = digest(OUT / f"centers_{i:02d}.npy")
            atomic(OUT / f"scenario_{i:02d}.json", row)
            all_rows.append(row)
            del x, wt, centers, local, local_weights
            torch.cuda.empty_cache()
        atomic(OUT / "summary.json", {"status": "complete_exploratory", "scenarios": all_rows,
            "limitations": inventory["limitations"] + ["no function labels were supplied to fitting or comparison", "resamples share discovery material and are not independent datasets"]})
        atomic(status, {"status": "complete", "completed": len(all_rows), "total": len(scenarios),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
