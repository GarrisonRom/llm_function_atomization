#!/usr/bin/env python3
"""Check the planned mixed training union without using GPU or test data."""
import collections
import hashlib
import json
from pathlib import Path

data = Path("outputs/experiments/scale_four_operations_v0_1/data")
manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
seen = set(); counts = collections.Counter(); duplicates = []
for op in ("produce", "judge", "choose", "change"):
    path = data / f"{op}_candidate_train.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["files"][path.name]["sha256"]:
        raise ValueError(f"Hash mismatch: {path}")
    for line in path.open(encoding="utf8"):
        row = json.loads(line)
        if row["operation"] != op:
            raise ValueError(f"Operation mismatch: {row['sample_id']}")
        if row["sample_id"] in seen:
            duplicates.append(row["sample_id"])
        seen.add(row["sample_id"]); counts[op] += 1
print("MIXED_INPUTS", dict(counts), "duplicates", len(duplicates), duplicates[:5], flush=True)
if duplicates:
    raise ValueError("Mixed training would contain duplicate IDs")
