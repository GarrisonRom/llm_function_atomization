#!/usr/bin/env python3
"""Paired exact-conversation analysis of already captured SFT token gradients."""
from __future__ import annotations

from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from classify_answer_bags import atomic
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2"
PRIVATE = BASE / "gradient_capture/plan/private_selection.jsonl"
OUT = BASE / "matched_existing_answer_gradient_20261123_v0_1"
OPS = ("produce", "judge", "choose", "change")
PARTS = ("gradient_discovery", "gradient_development", "gradient_confirmation")
SEED, ITERATIONS = 20261123, 2000


def unit(x):
    n = float(np.linalg.norm(x))
    return None if not np.isfinite(n) or n <= 0 else x / n


def main():
    provenance = json.loads((CAP / "provenance.json").read_text(encoding="utf-8"))
    status = json.loads((CAP / "status.json").read_text(encoding="utf-8"))
    coord_path = BASE / "sft/parameter_coordinates.json"
    if status["status"] != "complete" or digest(PRIVATE) != provenance["selection_sha256"] or digest(coord_path) != provenance["coordinate_sha256"]:
        raise ValueError("capture inputs changed or incomplete")
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve reached")
    rows = read_jsonl(PRIVATE)
    groups, partitions = defaultdict(list), defaultdict(set)
    for r in rows:
        key = (r["partition"], r["material_group_id"])
        groups[key].append(r); partitions[r["material_group_id"]].add(r["partition"])
    if any(len(x) > 1 for x in partitions.values()):
        raise ValueError("material group crosses partitions")
    eligible, rejected = {}, Counter()
    for key, values in groups.items():
        if len({v["operation"] for v in values}) < 2:
            continue
        context = [v["input"].get("context") for v in values]
        if any(not isinstance(x, list) for x in context):
            rejected["missing_conversation_context"] += 1; continue
        serial = [json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for x in context]
        if len(set(serial)) != 1:
            rejected["conversation_not_exactly_equal"] += 1; continue
        if len({v["source_dataset"] for v in values}) != 1:
            rejected["mixed_source_within_group"] += 1; continue
        eligible[key] = sorted(values, key=lambda r: r["anonymous_answer_id"])
    selected = [r for key in sorted(eligible) for r in eligible[key]]
    if not selected or len({r["anonymous_answer_id"] for r in selected}) != len(selected):
        raise ValueError("matched subset empty or duplicated")
    p = json.loads(coord_path.read_text(encoding="utf-8"))["selected_count"]
    OUT.mkdir(exist_ok=False)
    state, started = OUT / "status.json", time.monotonic()
    try:
        vectors_path = OUT / "answer_mean_gradients.npy"
        matrix = np.lib.format.open_memmap(vectors_path, mode="w+", dtype=np.float32, shape=(len(selected), p))
        index = {}
        with (OUT / "answer_index.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for i, row in enumerate(selected):
                aid = row["anonymous_answer_id"]
                seq = CAP / "sequences" / aid
                meta = json.loads((seq / "metadata.json").read_text(encoding="utf-8"))
                path = seq / "token_gradients.npy"
                if meta["status"] != "batch_reconstruction_verified" or digest(path) != meta["gradient_sha256"]:
                    raise ValueError("unverified or changed token gradients: " + aid)
                a = np.load(path, mmap_mode="r", allow_pickle=False)
                length = row["tokenized"]["answer_length"]
                if a.shape != (length + 1, p):
                    raise ValueError("unexpected shape")
                v = np.mean(a, axis=0, dtype=np.float64)
                if not np.isfinite(v).all() or np.linalg.norm(v) <= 0:
                    raise ValueError("invalid answer mean gradient")
                matrix[i] = v.astype(np.float32)
                index[aid] = i
                f.write(json.dumps({"row_index": i, "anonymous_answer_id": aid,
                    "material_group_id": row["material_group_id"], "partition": row["partition"],
                    "operation": row["operation"], "source_dataset": row["source_dataset"],
                    "target_tokens_including_eos": length + 1}, separators=(",", ":")) + "\n")
                if i % 20 == 0 or i + 1 == len(selected):
                    matrix.flush(); f.flush()
                    atomic(state, {"status": "aggregating_token_gradients", "completed_answers": i + 1,
                                   "total_answers": len(selected), "elapsed_seconds": round(time.monotonic()-started,1)})
        matrix.flush()
        vectors, group_meta = {}, []
        for key, values in sorted(eligible.items()):
            by_op = defaultdict(list)
            for r in values:
                by_op[r["operation"]].append(matrix[index[r["anonymous_answer_id"]]].astype(np.float64))
            vectors[key] = {op: np.mean(v, axis=0) for op, v in by_op.items()}
            group_meta.append({"partition": key[0], "material_group_id": key[1],
                "source_dataset": values[0]["source_dataset"], "operation_answer_counts": {op:len(v) for op,v in by_op.items()}})
        pair_details, summary = [], {"status": "complete", "answers": len(selected), "matched_groups": len(eligible),
            "rejected_groups": dict(rejected), "source_answer_counts": dict(Counter(r["source_dataset"] for r in selected)),
            "partitions": {}, "direction_transfer": {}, "limitations": [
                "all reported groups are selected from the existing capture; incomplete and imbalanced function pairs",
                "same context does not mean the same candidate response, task, instruction, target length or format",
                "all retained source labels must be checked; this analysis is not cross-source validation",
                "teacher-forced token-average NLL gradients include EOS and are not batch-clipped gradients or optimizer updates",
                "a common warm checkpoint is used for independent SFT branches, not a continuous training trajectory",
                "functional labels are used in this paired analysis, not in anonymous structure discovery",
                "descriptive gradient similarity does not prove a causal function or SFT benefit"]}
        pairs = list(itertools.combinations(OPS, 2))
        normalized_tau = {}
        for part in PARTS:
            summary["partitions"][part] = {}
            for f1, f2 in pairs:
                sample = []
                for key, g in sorted(vectors.items()):
                    if key[0] != part or f1 not in g or f2 not in g:
                        continue
                    a, b = unit(g[f1]), unit(g[f2])
                    tau = unit(g[f1] - g[f2])
                    if a is None or b is None or tau is None:
                        rejected["zero_or_invalid_pair"] += 1; continue
                    sample.append((key[1], a, b, tau))
                    pair_details.append({"partition": part, "material_group_id": key[1], "function_a": f1,
                        "function_b": f2, "same_material_cosine": float(a @ b)})
                n = len(sample); label = f1 + "__" + f2
                normalized_tau[(part, label)] = [x[3] for x in sample]
                if n:
                    a = np.stack([x[1] for x in sample]); b = np.stack([x[2] for x in sample])
                    same = float(np.einsum("ij,ij->", a, b) / n)
                    cross = float((a.sum(axis=0) @ b.sum(axis=0) - np.einsum("ij,ij->", a, b)) / (n * (n - 1))) if n > 1 else None
                    summary["partitions"][part][label] = {"material_groups": n, "same_material_mean_cosine": same,
                        "different_material_mean_cosine": cross, "same_minus_different": same-cross if cross is not None else None}
                else:
                    summary["partitions"][part][label] = {"material_groups": 0, "same_material_mean_cosine": None,
                        "different_material_mean_cosine": None, "same_minus_different": None}
        for f1, f2 in pairs:
            label = f1 + "__" + f2
            train, confirm = normalized_tau[(PARTS[0], label)], normalized_tau[(PARTS[2], label)]
            direction = unit(np.mean(train, axis=0)) if train else None
            if direction is None or not confirm:
                summary["direction_transfer"][label] = {"discovery_groups": len(train), "confirmation_groups": len(confirm),
                    "mean_confirmation_alignment": None, "interval": None}
                continue
            scores = np.asarray([float(v @ direction) for v in confirm])
            interval = None
            if len(scores) >= 2:
                rng = np.random.Generator(np.random.PCG64(SEED))
                draws = rng.integers(0, len(scores), size=(ITERATIONS, len(scores)))
                interval = [float(x) for x in np.quantile(scores[draws].mean(axis=1), [.025,.975])]
            summary["direction_transfer"][label] = {"discovery_groups": len(train), "confirmation_groups": len(confirm),
                "mean_confirmation_alignment": float(scores.mean()), "interval": interval,
                "bootstrap_seed": SEED, "bootstrap_iterations": ITERATIONS,
                "interval_scope": "confirmation material groups only; discovery direction fixed"}
        with (OUT / "paired_groups.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for x in pair_details:
                f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
        with (OUT / "group_metadata.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for x in group_meta:
                f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary["rejected_groups"] = dict(rejected)
        atomic(OUT / "summary.json", summary)
        atomic(OUT / "manifest.json", {"status": "complete", "capture_provenance_sha256": digest(CAP / "provenance.json"),
            "private_selection_sha256": digest(PRIVATE), "coordinate_sha256": digest(coord_path),
            "script_sha256": digest(Path(__file__)), "vectors_sha256": digest(vectors_path),
            "answer_index_sha256": digest(OUT / "answer_index.jsonl"), "summary_sha256": digest(OUT / "summary.json")})
        atomic(state, {"status": "complete", "completed_answers": len(selected), "elapsed_seconds": round(time.monotonic()-started,1)})
    except BaseException as exc:
        atomic(state, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                       "elapsed_seconds": round(time.monotonic()-started,1)})
        raise


if __name__ == "__main__":
    main()
