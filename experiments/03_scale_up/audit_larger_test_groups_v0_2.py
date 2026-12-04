#!/usr/bin/env python3
"""Check known test group IDs against larger development, without reading answers."""
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
DATASET = ROOT / "data/processed/functional_atoms/v0.10.2"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


manifest = json.loads((OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
dataset_manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf8"))
references = DATASET / "final_test/references.jsonl"
if sha(references) != dataset_manifest["test_artifacts_sha256"]["final_test/references.jsonl"]:
    raise ValueError("Project test references hash mismatch")
groups = set()
for op in ("produce", "judge", "choose", "change"):
    for split in ("candidate_train", "candidate_validation"):
        path = OUTPUT / "data" / f"{op}_{split}.jsonl"
        if sha(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError("Larger development hash mismatch")
        for line in path.open(encoding="utf8"):
            row = json.loads(line)
            groups.update(row["group_keys"])
overlaps = []; records = 0
for line in references.open(encoding="utf8"):
    row = json.loads(line)
    records += 1
    if groups.intersection(row["group_keys"]):
        overlaps.append(row["sample_id"])
result = {"status": "complete" if not overlaps else "overlap_detected", "test_reference_records": records,
          "overlapping_test_records": len(overlaps), "test_ids_with_overlap": overlaps[:100],
          "development_manifest_sha256": sha(OUTPUT / "data/manifest.json"),
          "test_references_sha256": sha(references),
          "limitations": ["This script reads only group IDs and sample IDs from the reference records, not answer fields.",
                          "Unknown semantic duplicates, translations and pretraining exposure are not covered."]}
destination = OUTPUT / "data/test_group_audit_v0_2.json"
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("LARGER_GROUP_AUDIT", json.dumps({k: v for k, v in result.items() if k != "test_ids_with_overlap"}), flush=True)
if overlaps:
    raise SystemExit(1)
