#!/usr/bin/env python3
"""Re-evaluate saved anonymous fits at the user's post hoc 0.6 ARI threshold.

This never refits centers or reads answer-level functionality labels. The original
projection is linked read-only by convention; original outputs remain untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from cluster_anonymous_spans import ROOT, answer_windows, atomic, digest


def choose_saved_fit(selection, original_cfg, threshold):
    revised = []
    expected_seeds = set(original_cfg["cluster_initialization_seeds"])
    expected_k = set(original_cfg["cluster_candidates"])
    entries = selection["settings"]
    if {item["k"] for item in entries} != expected_k or len(entries) != len(expected_k):
        raise ValueError("saved_k_settings_differ_from_frozen_config")
    for item in entries:
        updated = dict(item)
        trials = item["trials"]
        valid = [trial for trial in trials if "objective" in trial]
        if {trial["seed"] for trial in trials} != expected_seeds or len(trials) != len(expected_seeds):
            raise ValueError("saved_initializations_differ_from_frozen_config")
        ari, sil = item.get("median_initialization_ari"), item.get("development_silhouette")
        coverage, minimum = item.get("silhouette_coverage"), item.get("minimum_training_answers_per_cluster")
        good_numbers = all(isinstance(x, (float, int)) and math.isfinite(x)
                           for x in (ari, sil, coverage, minimum))
        passed = bool(len(valid) == len(expected_seeds) and good_numbers and
                      coverage >= original_cfg["minimum_silhouette_coverage"] and
                      minimum >= original_cfg["minimum_cluster_answers"] and ari >= threshold)
        if valid:
            best = min(valid, key=lambda trial: (trial["objective"], trial["seed"]))
            if item.get("best_seed") != best["seed"]:
                raise ValueError("saved_best_seed_does_not_match_frozen_selection_rule")
        updated["original_passed_at_0_7"] = bool(item.get("passed"))
        updated["passed"] = passed
        revised.append(updated)
    accepted = [item for item in revised if item["passed"]]
    if not accepted:
        raise RuntimeError("no_saved_structure_passes_posthoc_ari_threshold")
    chosen = min(accepted, key=lambda item: (-item["development_silhouette"], item["k"]))
    return revised, chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    original_config_path = ROOT / cfg["source_structure_config"]
    original = json.loads(original_config_path.read_text(encoding="utf-8"))
    threshold = cfg["minimum_median_ari"]
    if threshold != 0.6 or original["minimum_median_ari"] != cfg["expected_original_minimum_median_ari"]:
        raise ValueError("unexpected_original_or_user_threshold")
    source = ROOT / cfg["source_structure_directory"]
    capture = ROOT / cfg["capture_directory"]
    projection = source / "projection"
    old_clusters = source / "clusters"
    if (ROOT / original["output_directory"]).resolve() != source.resolve():
        raise ValueError("source_structure_config_directory_mismatch")
    if (ROOT / original["gradient_output_directory"] / original["capture_name"]).resolve() != capture.resolve():
        raise ValueError("source_structure_config_capture_mismatch")
    old_status = json.loads((old_clusters / "status.json").read_text(encoding="utf-8"))
    project = json.loads((projection / "manifest.json").read_text(encoding="utf-8"))
    capstate = json.loads((capture / "status.json").read_text(encoding="utf-8"))
    if (old_status.get("status") != "failed_or_interrupted" or
            old_status.get("error") != "no anonymous structure passed the predeclared stability criteria" or
            project.get("status") != "anonymous_projection_complete_not_clustered" or
            capstate.get("status") != "complete" or
            project["config_sha256"] != digest(original_config_path) or
            project["anonymous_answers_sha256"] != digest(capture / "anonymous_answers.jsonl") or
            project["sequence_digests_sha256"] != digest(projection / "sequence_digests.jsonl")):
        raise ValueError("source_run_or_projection_provenance_mismatch")
    if cfg["gpu_max_memory_fraction"] > 0.4 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource_limits_outside_original_contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient_free_gpu_memory")
    selection_file = old_clusters / "model_selection.json"
    source_selection_hash = digest(selection_file)
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    revised, chosen = choose_saved_fit(selection, original, threshold)
    k, seed = chosen["k"], chosen["best_seed"]
    source_center = old_clusters / f"centers_k{k:02d}_seed{seed}.npy"
    source_center_hash = digest(source_center)
    saved_centers = np.load(source_center, allow_pickle=False)
    if saved_centers.shape != (k, project["dimension"]) or not np.isfinite(saved_centers).all():
        raise ValueError("saved_centers_invalid")
    bags = [json.loads(line) for line in (capture / "anonymous_answers.jsonl").open(encoding="utf-8")]
    allowed = {"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"}
    if len(bags) != capstate["completed_sequences"] or any(set(b) != allowed for b in bags):
        raise ValueError("anonymous_answer_metadata_changed")
    projections = [json.loads(line) for line in (projection / "sequence_digests.jsonl").open(encoding="utf-8")]
    projection_hashes = {item["anonymous_answer_id"]: item["sha256"] for item in projections}
    if len(projections) != len(bags) or set(projection_hashes) != {b["anonymous_answer_id"] for b in bags}:
        raise ValueError("projection_digest_entries_mismatch")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "projection").symlink_to(os.path.relpath(projection, out), target_is_directory=True)
    clusters = out / "clusters"
    clusters.mkdir()
    status = clusters / "status.json"
    started = time.monotonic()
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dst_center = clusters / source_center.name
        shutil.copyfile(source_center, dst_center)
        if digest(dst_center) != source_center_hash:
            raise ValueError("copied_center_hash_mismatch")
        atomic(clusters / "model_selection.json", {
            **{key: value for key, value in selection.items() if key != "settings"},
            "settings": revised,
            "selection_context": cfg["threshold_change_context"],
            "original_threshold": original["minimum_median_ari"],
            "revised_threshold": threshold,
            "source_model_selection_sha256": source_selection_hash,
            "centers_refit": False,
        })
        centers = torch.tensor(saved_centers, dtype=torch.float32, device="cuda")
        assignment_dir = clusters / "anonymous_assignments"
        assignment_dir.mkdir()
        assignment_digests = []
        all_counts = Counter()
        for index, bag in enumerate(bags):
            if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                raise RuntimeError("disk_reserve_reached")
            aid = bag["anonymous_answer_id"]
            if digest(projection / "sequences" / (aid + ".npy")) != projection_hashes[aid]:
                raise ValueError("projected_token_gradients_changed")
            starts, ends, prefix = answer_windows(bag, capture, projection)
            count = len(starts)
            cluster = np.full(count, -1, dtype=np.int16)
            near = np.full(count, np.nan, dtype=np.float32)
            margin = np.full(count, np.nan, dtype=np.float32)
            for start in range(0, count, 512):
                stop = min(start + 512, count)
                values = (prefix[ends[start:stop]] - prefix[starts[start:stop]]).astype(np.float32)
                vectors = torch.tensor(values, device="cuda")
                norms = torch.linalg.vector_norm(vectors, dim=1)
                ok = torch.isfinite(norms) & (norms > 0)
                if bool(ok.any()):
                    sims = (vectors[ok] / norms[ok, None]) @ centers.T
                    best_id = torch.argmax(sims, dim=1)
                    best_value = sims.gather(1, best_id[:, None])[:, 0]
                    other = sims.clone()
                    other.scatter_(1, best_id[:, None], float("-inf"))
                    pos = np.flatnonzero(ok.cpu().numpy()) + start
                    cluster[pos] = best_id.cpu().numpy().astype(np.int16)
                    near[pos] = best_value.cpu().numpy()
                    margin[pos] = (best_value - other.max(dim=1).values).cpu().numpy()
            score = near + margin
            decision = np.zeros(count, dtype=np.uint8)
            blocked_by = np.full(count, -1, dtype=np.int32)
            valid = np.flatnonzero(cluster >= 0)
            ranking = valid[np.lexsort((ends[valid], starts[valid], -score[valid]))]
            selected = []
            for j in ranking.tolist():
                if len(selected) >= original["max_representatives_per_answer"]:
                    decision[j] = 3
                    continue
                blockers = [a for a in selected if max(0, min(int(ends[j]), int(ends[a])) -
                            max(int(starts[j]), int(starts[a]))) > original["maximum_representative_overlap_tokens"]]
                if blockers:
                    decision[j], blocked_by[j] = 2, blockers[0]
                else:
                    decision[j] = 1
                    selected.append(j)
            target = assignment_dir / (aid + ".npz")
            np.savez_compressed(target, cluster_id=cluster, core_cosine=near, margin=margin,
                                unsupervised_score=score, representative_decision=decision, blocked_by=blocked_by)
            assignment_digests.append({"anonymous_answer_id": aid, "sha256": digest(target)})
            all_counts.update({"answers": 1, "candidate_spans": count, "zero_or_invalid": count - len(valid),
                               "representatives": len(selected)})
            if index % 20 == 0:
                atomic(status, {"status": "assigning_saved_centers_posthoc_ari06", "answers": index + 1,
                    "total_answers": len(bags), "selected_k": k,
                    "elapsed_seconds": round(time.monotonic() - started, 1)})
        if digest(selection_file) != source_selection_hash or digest(source_center) != source_center_hash:
            raise ValueError("source_selection_or_center_changed_during_assignment")
        digest_path = clusters / "assignment_digests.jsonl"
        with digest_path.open("x", encoding="utf-8", newline="\n") as sink:
            for item in assignment_digests:
                sink.write(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n")
        atomic(clusters / "summary.json", {
            "status": "anonymous_structure_frozen", "selected_k": k, "selected_seed": seed,
            "selected_centers_sha256": digest(dst_center), "model_selection_sha256": digest(clusters / "model_selection.json"),
            "counts": dict(all_counts), "assignment_digests_sha256": digest(digest_path),
            "anonymous_answers_sha256": digest(capture / "anonymous_answers.jsonl"),
            "projection_manifest_sha256": digest(projection / "manifest.json"),
            "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
            "source_fit_config_sha256": digest(original_config_path),
            "source_fitting_script_sha256_at_resume": digest(ROOT / "experiments/11_paper_pipeline/cluster_anonymous_spans.py"),
            "source_model_selection_sha256": source_selection_hash, "source_center_sha256": source_center_hash,
            "original_ari_threshold": original["minimum_median_ari"], "posthoc_ari_threshold": threshold,
            "selected_development_median_ari": chosen["median_initialization_ari"],
            "selected_fit_converged": next(trial["converged"] for trial in chosen["trials"] if trial["seed"] == seed),
            "decision_codes": {"0": "invalid_projection", "1": "representative_selected",
                               "2": "overlap_blocked", "3": "representative_limit_reached"},
            "label_visibility": original["label_visibility"],
            "limitations": [cfg["threshold_change_context"], "Selected fit did not reach exact assignment convergence in 50 iterations."],
        })
        atomic(status, {"status": "complete", "selected_k": k, "selected_seed": seed,
                        "counts": dict(all_counts), "posthoc_ari_threshold": threshold,
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
