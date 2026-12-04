#!/usr/bin/env python3
"""Independently select matched spans and aggregate their unprojected gradients."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from train_sft_baselines import digest

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def blocker(j, chosen, starts, ends, maximum):
    for a in chosen:
        overlap = max(0, min(int(ends[j]), int(ends[a])) - max(int(starts[j]), int(starts[a])))
        if overlap > maximum:
            return a
    return -1


def joint_select(starts, ends, cluster, scores, cfg):
    valid = np.flatnonzero((cluster >= 0) & np.isfinite(scores))
    decisions = np.zeros(len(cluster), dtype=np.uint8)
    blocked = np.full(len(cluster), -1, dtype=np.int32)
    ranking = valid[np.lexsort((ends[valid], starts[valid], -scores[valid]))]
    selected = []
    for j in ranking.tolist():
        if len(selected) >= cfg["max_spans_per_answer"]:
            decisions[j] = 3
            continue
        a = blocker(j, selected, starts, ends, cfg["maximum_overlap_tokens"])
        if a >= 0:
            decisions[j], blocked[j] = 2, a
        else:
            decisions[j] = 1
            selected.append(j)
    return selected, decisions, blocked


def matched_select(starts, ends, valid, lengths, scores, cfg, rng=None):
    """Sort by score, or random permutation, for each requested length."""
    decisions = np.zeros(len(starts), dtype=np.uint8)
    decisions[valid] = 3
    blocked = np.full(len(starts), -1, dtype=np.int32)
    selected, trace = [], []
    for width in sorted(lengths):
        pool = np.flatnonzero(valid & ((ends - starts) == width))
        pool = pool[np.lexsort((ends[pool], starts[pool]))]
        if rng is None:
            pool = pool[np.lexsort((ends[pool], starts[pool], -scores[pool]))]
        else:
            pool = rng.permutation(pool)
        found, examined = None, 0
        for j in pool.tolist():
            examined += 1
            a = blocker(j, selected, starts, ends, cfg["maximum_overlap_tokens"])
            if a >= 0:
                if decisions[j] != 1:
                    decisions[j], blocked[j] = 2, a
                continue
            found = j
            decisions[j], blocked[j] = 1, -1
            selected.append(j)
            break
        trace.append({"width": int(width), "pool_count": len(pool), "examined": examined,
                      "selected_index": found})
        if found is None:
            return False, selected, decisions, blocked, trace
    return True, selected, decisions, blocked, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    gradient = ROOT / cfg["gradient_output_directory"]
    capture = gradient / cfg["capture_name"]
    structure = ROOT / cfg["structure_directory"] / "clusters"
    classification = ROOT / cfg["classification_directory"]
    sft = ROOT / cfg["sft_directory"]
    cm = json.loads((classification / "manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads((structure / "summary.json").read_text(encoding="utf-8"))
    if (cm.get("status") != "complete" or frozen.get("status") != "anonymous_structure_frozen" or
            cm["anonymous_structure_summary_sha256"] != digest(structure / "summary.json") or
            cm["summary_sha256"] != digest(classification / "summary.json") or
            cm["model_sha256"]["anonymous_structure"] != digest(classification / "anonymous_structure_model.npz") or
            frozen["assignment_digests_sha256"] != digest(structure / "assignment_digests.jsonl")):
        raise ValueError("frozen structure or weak classifier provenance changed")
    private = gradient / "plan/private_selection.jsonl"
    if cm["private_selection_sha256"] != digest(private):
        raise ValueError("private answer labels changed")
    provenance = json.loads((capture / "provenance.json").read_text(encoding="utf-8"))
    coordinate_path = sft / "parameter_coordinates.json"
    if provenance["coordinate_sha256"] != digest(coordinate_path):
        raise ValueError("parameter coordinates changed")
    coordinates = json.loads(coordinate_path.read_text(encoding="utf-8"))
    p = coordinates["selected_count"]
    assignment_digests = {r["anonymous_answer_id"]: r["sha256"] for r in
                          (json.loads(x) for x in (structure / "assignment_digests.jsonl").open(encoding="utf-8"))}
    private_rows = [json.loads(x) for x in private.open(encoding="utf-8")]
    rows = sorted((r for r in private_rows if r["partition"] == cfg["direction_partition"]),
                  key=lambda r: r["sample_id"].encode("utf-8"))
    if len({r["anonymous_answer_id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("empty or repeated discovery answers")
    with np.load(classification / "anonymous_structure_model.npz", allow_pickle=False) as model:
        w = model["weights"].copy()
    if w.shape != (frozen["selected_k"], 4) or not np.isfinite(w).all():
        raise ValueError("unexpected weak classifier shape")
    relative = w - (w.sum(axis=1, keepdims=True) - w) / 3.0
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    (out / "answer_decisions").mkdir()
    started = time.monotonic()
    try:
        rng = np.random.Generator(np.random.PCG64(cfg["random_seed"]))
        modes = ("joint", "structure_only", "matched_random")
        sums = {(op, mode): np.zeros(p, dtype=np.float64) for op in cfg["operations"] for mode in modes}
        accepted = Counter()
        stats = Counter()
        selection_hashes = []
        with (out / "answer_trace.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for number, row in enumerate(rows):
                if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                    raise RuntimeError("disk reserve reached during span selection")
                aid, op = row["anonymous_answer_id"], row["operation"]
                if op not in cfg["operations"]:
                    raise ValueError("unknown direction function")
                seq = capture / "sequences" / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                grad_file, span_file = seq / "token_gradients.npy", seq / "span_index.npz"
                assign_file = structure / "anonymous_assignments" / (aid + ".npz")
                if (meta.get("status") != "batch_reconstruction_verified" or
                        digest(grad_file) != meta["gradient_sha256"] or
                        digest(span_file) != meta["span_index_sha256"] or
                        digest(assign_file) != assignment_digests.get(aid)):
                    raise ValueError("raw token gradient, candidates or frozen assignments changed")
                with np.load(span_file, allow_pickle=False) as z, np.load(assign_file, allow_pickle=False) as a:
                    starts, ends = z["start"].copy(), z["end"].copy()
                    cluster, unsup = a["cluster_id"].copy(), a["unsupervised_score"].copy()
                if not (len(starts) == len(ends) == len(cluster) == len(unsup)):
                    raise ValueError("candidate counts mismatch")
                valid = (cluster >= 0) & (cluster < len(relative)) & np.isfinite(unsup)
                final_score = np.full(len(cluster), np.nan, dtype=np.float64)
                final_score[valid] = unsup[valid] + cfg["association_coefficient"] * relative[cluster[valid], cfg["operations"].index(op)]
                joint, dj, bj = joint_select(starts, ends, cluster, final_score, cfg)
                reason, structure_trace, random_traces = "", [], []
                ds = np.zeros(len(cluster), dtype=np.uint8)
                dr = np.zeros(len(cluster), dtype=np.uint8)
                bs = np.full(len(cluster), -1, dtype=np.int32)
                br = np.full(len(cluster), -1, dtype=np.int32)
                structural, random_spans = [], []
                if not joint:
                    reason = "no_valid_joint_span"
                else:
                    lengths = sorted(int(ends[j] - starts[j]) for j in joint)
                    ok, structural, ds, bs, structure_trace = matched_select(
                        starts, ends, valid, lengths, unsup, cfg)
                    if not ok:
                        reason = "structure_length_overlap_match_failed"
                    else:
                        for attempt in range(1, cfg["random_matching_restarts"] + 1):
                            ok_random, random_spans, dr, br, trace = matched_select(
                                starts, ends, valid, lengths, unsup, cfg, rng)
                            random_traces.append({"attempt": attempt, "steps": trace})
                            if ok_random:
                                break
                        if not ok_random:
                            reason = "random_length_overlap_match_failed"
                if not reason:
                    raw = np.load(grad_file, mmap_mode="r", allow_pickle=False)
                    if raw.shape != (row["tokenized"]["answer_length"] + 1, p):
                        raise ValueError("unprojected token gradient shape differs")
                    for mode, chosen in (("joint", joint), ("structure_only", structural), ("matched_random", random_spans)):
                        avg = np.zeros(p, dtype=np.float64)
                        for j in chosen:
                            avg += np.sum(raw[int(starts[j]):int(ends[j])], axis=0, dtype=np.float64) / len(chosen)
                        if not np.isfinite(avg).all():
                            raise ValueError("non-finite true span gradient")
                        sums[(op, mode)] += avg
                    accepted[op] += 1
                    stats["accepted_answers"] += 1
                else:
                    stats[reason] += 1
                file = out / "answer_decisions" / (aid + ".npz")
                np.savez_compressed(file, final_score=final_score, joint_decision=dj, joint_blocked_by=bj,
                                    structure_decision=ds, structure_blocked_by=bs,
                                    random_decision=dr, random_blocked_by=br)
                selection_hashes.append({"anonymous_answer_id": aid, "sha256": digest(file)})
                record = {"anonymous_answer_id": aid, "operation": op, "candidate_count": len(starts),
                    "accepted_for_all_directions": not bool(reason), "exclusion_reason": reason,
                    "joint_indexes": joint, "structure_only_indexes": structural, "matched_random_indexes": random_spans,
                    "structure_match_trace": structure_trace, "random_matching_traces": random_traces}
                log.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                if number % 20 == 0:
                    atomic(status, {"status": "selecting_and_aggregating", "answers": number + 1,
                        "total_answers": len(rows), "accepted": sum(accepted.values()),
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        directions, norms = {}, {}
        for op in cfg["operations"]:
            if not accepted[op]:
                raise ValueError("no matched direction answers for " + op)
            for mode in modes:
                vector = sums[(op, mode)] / accepted[op]
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm) or norm == 0:
                    raise ValueError("invalid aggregate gradient direction")
                directions[op + "_" + mode] = (-vector / norm).astype(np.float32)
                norms[op + "_" + mode] = norm
        np.savez_compressed(out / "directions.npz", **directions)
        names = sorted(directions)
        cosine = [[float(np.dot(directions[a].astype(np.float64), directions[b].astype(np.float64)))
                   for b in names] for a in names]
        with (out / "decision_digests.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for record in selection_hashes:
                f.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        atomic(out / "summary.json", {"status": "directions_frozen", "answer_counts": dict(accepted),
            "selection_counts": dict(stats), "gradient_norms_before_negative_unit_normalization": norms,
            "direction_names": names, "direction_cosine": cosine,
            "decision_codes": {"0": "invalid_or_not_considered_due_to_paired_exclusion", "1": "selected",
                               "2": "overlap_blocked_at_examined_step", "3": "not_selected_after_rank_or_quota"},
            "rounding": "input float32 token gradients; span sum and both averaging axes in float64; final unit direction float32",
            "random": "one PCG64 stream, sample_id byte order, length ascending, pool start/end order before permutation",
            "limits": ["Classifier associations are answer-level and do not make selected windows span truth.",
                       "Directions are local to one common checkpoint and one LoRA coordinate layout.",
                       "Data, sources and quality remain exploratory."]})
        atomic(out / "manifest.json", {"status": "complete", "directions_sha256": digest(out / "directions.npz"),
            "summary_sha256": digest(out / "summary.json"), "trace_sha256": digest(out / "answer_trace.jsonl"),
            "decision_digests_sha256": digest(out / "decision_digests.jsonl"),
            "classification_manifest_sha256": digest(classification / "manifest.json"),
            "structure_summary_sha256": digest(structure / "summary.json"),
            "capture_provenance_sha256": digest(capture / "provenance.json"),
            "coordinate_sha256": digest(coordinate_path), "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)), "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "accepted_answers": sum(accepted.values()),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
