#!/usr/bin/env python3
"""Load the larger paired dataset with grouping, audit and source hash checks."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_scaled_experiment_v0_1.json"


def config():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    if (not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"])
            or cfg["methods"] != ["F0", "A1", "F1", "F1T", "A1G"]
            or cfg["operations"] != ["produce", "judge", "choose", "change"]
            or cfg["lora_dropout"] != 0 or cfg["epochs"] < 1
            or cfg["gradient_accumulation_pairs"] < 1 or cfg["temperature"] <= 0):
        raise ValueError("Invalid scaled experiment configuration")
    return cfg


def components(rows):
    """Return stable connected components from all recorded keys across operations."""
    parent, owner = list(range(len(rows))), {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for index, row in enumerate(rows):
        keys = row.get("source_group_keys")
        if not keys or not all(isinstance(k, str) and k for k in keys):
            raise ValueError("Missing or invalid source-group keys")
        for key in keys:
            if key in owner:
                a, b = find(index), find(owner[key])
                if a != b:
                    parent[b] = a
            else:
                owner[key] = index
    members = collections.defaultdict(list)
    for index, row in enumerate(rows):
        members[find(index)].append(row["pair_id"])
    result = {}
    for ids in members.values():
        group = hashlib.sha256(json.dumps(sorted(ids), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        for item in ids:
            if item in result:
                raise ValueError(f"Duplicate pair ID: {item}")
            result[item] = group
    return result


def load_scaled(cfg, split):
    if split not in ("candidate_train", "candidate_validation"):
        raise ValueError(f"Unsupported split: {split}")
    data_cfg_path = ROOT / cfg["scaled_data_config"]
    data_cfg = json.loads(data_cfg_path.read_text(encoding="utf8"))
    root = ROOT / data_cfg["output_dir"]
    manifest_path = root / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    audit_path = root / "audit_v0_1/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf8"))
    if (manifest.get("status") != "complete" or manifest.get("config_sha256") != sha(data_cfg_path)
            or audit.get("status") != "complete" or audit.get("failed_pairs") != 0
            or audit.get("dataset_manifest_sha256") != sha(manifest_path)
            or audit.get("config_sha256") != sha(data_cfg_path)
            or audit.get("known_train_validation_group_overlap") != 0
            or audit.get("known_pilot_train_validation_group_overlap") != 0):
        raise ValueError("Scaled data or audit is missing, failed, or mismatched")
    groups, flat = {}, []
    for operation in cfg["operations"]:
        path = root / "data" / f"{operation}_{split}.jsonl"
        info = manifest["files"][path.name]
        if sha(path) != info["sha256"]:
            raise ValueError(f"Pair file hash mismatch: {path}")
        with path.open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) != info["pairs"] or not rows:
            raise ValueError(f"Pair count mismatch: {path}")
        for row in rows:
            if row.get("operation") != operation or row.get("split") != split or len(row.get("views", [])) != 2:
                raise ValueError(f"Invalid pair in {path.name}")
        groups[operation] = rows
        flat.extend(rows)
    mapping = components(flat)
    metadata = {"dataset_manifest_sha256": sha(manifest_path), "audit_sha256": sha(audit_path),
                "rows": len(flat), "source_components": len(set(mapping.values()))}
    return groups, mapping, metadata
