#!/usr/bin/env python3
"""Freeze a stratified capture plan and estimate complete gradient storage."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from train_sft_baselines import choose_stratified, digest, keyhash

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, obj):
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    data = ROOT / cfg["data_directory"]
    output = ROOT / cfg["output_directory"]
    plan_dir = output / "plan"
    plan_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "exploratory_candidates_not_quality_approved":
        raise ValueError("data manifest is incomplete")
    selected, lengths, counts = [], [], Counter()
    group_partition, ids = {}, set()
    for partition, n in cfg["samples_per_operation"].items():
        path = data / (partition + ".jsonl")
        if digest(path) != manifest["outputs"][path.name]["sha256"]:
            raise ValueError("partition digest mismatch: " + partition)
        by_op = defaultdict(list)
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["partition"] != partition or row["operation"] not in cfg["operations"]:
                    raise ValueError("unexpected row in partition")
                group = row["material_group_id"]
                if group in group_partition and group_partition[group] != partition:
                    raise ValueError("material group across gradient partitions")
                group_partition[group] = partition
                by_op[row["operation"]].append(row)
        for op in cfg["operations"]:
            choice = choose_stratified(by_op[op], n, cfg["selection_seed"], partition + ":" + op)
            for row in choice:
                if row["sample_id"] in ids:
                    raise ValueError("repeated capture answer")
                ids.add(row["sample_id"])
                row["anonymous_answer_id"] = keyhash("anonymous-answer", row["sample_id"])
                selected.append(row)
                lengths.append(row["tokenized"]["answer_length"])
                counts[partition + "/" + op] += 1
                counts[partition + "/source/" + row["stratum"]] += 1
    selected.sort(key=lambda r: (r["partition"], keyhash(cfg["selection_seed"], "batch_order", r["sample_id"]),
                                 r["sample_id"].encode("utf-8")))
    target_tokens = sum(x + 1 for x in lengths)
    expected_bytes = target_tokens * cfg["trainable_parameter_count_expected"] * 4
    free = shutil.disk_usage(plan_dir).free
    reserve = (cfg["disk_min_remaining_gib"] + cfg["disk_extra_headroom_gib"]) * 1024**3
    if free < expected_bytes + reserve:
        raise RuntimeError(f"complete gradients exceed disk budget: {expected_bytes} bytes, {free} free, {reserve} reserve")
    path = plan_dir / "private_selection.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    lengths_np = np.asarray(lengths)
    result = {"status": "plan_frozen_not_yet_captured", "run_id": cfg["run_id"],
              "samples": len(selected), "counts": dict(counts),
              "selected_material_groups": len({r["material_group_id"] for r in selected}),
              "answer_tokens_excluding_eos": int(sum(lengths)), "recorded_tokens_including_eos": int(target_tokens),
              "answer_length_quantiles": {str(q): float(np.quantile(lengths_np, q)) for q in (0, .25, .5, .75, .95, 1)},
              "expected_uncompressed_gradient_bytes": expected_bytes,
              "expected_uncompressed_gradient_gib": expected_bytes / 1024**3,
              "disk_free_bytes_at_planning": free, "reserved_plus_headroom_bytes": reserve,
              "candidate_span_count": sum(sum(x - w + 1 for w in range(cfg["min_window_tokens"],
                         min(cfg["max_window_tokens"], x) + 1)) for x in lengths),
              "selection_sha256": digest(path), "data_manifest_sha256": digest(data / "manifest.json"),
              "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
              "limitations": manifest["limitations"]}
    atomic(plan_dir / "manifest.json", result)
    print("CAPTURE_PLAN", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
