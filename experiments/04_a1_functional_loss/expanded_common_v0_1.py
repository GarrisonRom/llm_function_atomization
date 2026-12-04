#!/usr/bin/env python3
"""Load, hash and group a broader, previously used development set for A1."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from train_v0_1 import CONFIG as PILOT_CONFIG, load_pairs

CONFIG = ROOT / "configs/training/a1_expanded_evaluation_v0_1.json"


def read_cfg():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def load_development(cfg):
    source = ROOT / cfg["source_experiment"]
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    if manifest.get("status") != "complete":
        raise ValueError("Source dataset is incomplete")
    pilot = json.loads(PILOT_CONFIG.read_text(encoding="utf8"))
    pilot_train = load_pairs(pilot, "candidate_train")
    train_groups = {key for rows in pilot_train.values() for row in rows for key in row["source_group_keys"]}
    rows, keys, seen = {}, [], set()
    parents = []
    group_owner = {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parents[b] = a

    overlap = set()
    file_summaries = {}
    for op in cfg["operations"]:
        path = source / f"{op}_candidate_validation.jsonl"
        digest = sha(path)
        expected = manifest["files"][path.name]
        if digest != expected["sha256"]:
            raise ValueError(f"Source development hash mismatch: {path.name}")
        selected = []
        with path.open(encoding="utf8") as handle:
            for line in handle:
                row = json.loads(line)
                key = (op, row["sample_id"])
                if key in seen or row["operation"] != op or not row.get("group_keys"):
                    raise ValueError(f"Duplicate, wrong operation or missing source group: {key}")
                if not all(isinstance(g, str) and g for g in row["group_keys"]):
                    raise ValueError(f"Invalid group key: {key}")
                seen.add(key)
                index = len(keys)
                keys.append(key)
                parents.append(index)
                for group in row["group_keys"]:
                    overlap.update([group] if group in train_groups else [])
                    if group in group_owner:
                        union(index, group_owner[group])
                    else:
                        group_owner[group] = index
                selected.append(row)
        if len(selected) != expected["rows"]:
            raise ValueError(f"Development row count mismatch: {path.name}")
        rows[op] = selected
        file_summaries[op] = {"path": str(path.relative_to(ROOT)), "sha256": digest, "rows": len(selected),
            "strata": dict(sorted(collections.Counter(x["stratum"] for x in selected).items())),
            "languages": dict(sorted(collections.Counter(x["language"] for x in selected).items())),
            "sources": dict(sorted(collections.Counter(x["source"]["dataset_id"] for x in selected).items()))}
    if overlap:
        raise ValueError(f"Known source-group overlap with A1 pilot training: {len(overlap)}")
    components = collections.defaultdict(list)
    for i, key in enumerate(keys):
        components[find(i)].append(key)
    group_by_sample = {}
    for members in components.values():
        name = hashlib.sha256(json.dumps(sorted(members), ensure_ascii=False, separators=(",", ":")).encode("utf8")).hexdigest()
        for key in members:
            group_by_sample[key] = name
    for op, values in rows.items():
        file_summaries[op]["connected_source_groups"] = len({group_by_sample[(op, row["sample_id"])] for row in values})
    metadata = {"status": "complete", "source_manifest_sha256": sha(source / "manifest.json"),
        "pilot_config_sha256": sha(PILOT_CONFIG), "pilot_data_manifest_sha256": sha(ROOT / cfg["pilot_experiment"] / "data/manifest.json"),
        "config_sha256": sha(CONFIG), "source_files": file_summaries,
        "rows": sum(map(len, rows.values())), "connected_source_groups_global": len(components),
        "known_group_overlap_with_pilot_train": len(overlap),
        "grouping": "Connected components of all recorded source group keys across operations; only known keys are checked.",
        "limits": cfg["limitations"]}
    return rows, group_by_sample, metadata
