#!/usr/bin/env python3
"""Check v0.2 views and their relationship to the earlier frozen views."""
import hashlib
import json
from pathlib import Path

ROOT = Path("outputs/experiments")
old = ROOT / "scale_four_operations_v0_1/data"
new = ROOT / "scale_four_operations_v0_2/data"
m_old = json.loads((old / "manifest.json").read_text(encoding="utf8"))
m_new = json.loads((new / "manifest.json").read_text(encoding="utf8"))
for op in ("produce", "judge", "choose", "change"):
    for split in ("candidate_train", "candidate_validation"):
        filename = f"{op}_{split}.jsonl"
        before = old / filename; after = new / filename
        for path, manifest in ((before, m_old), (after, m_new)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][filename]["sha256"]:
                raise ValueError(f"Hash mismatch: {path}")
        before_ids = {json.loads(line)["sample_id"] for line in before.open(encoding="utf8")}
        after_ids = {json.loads(line)["sample_id"] for line in after.open(encoding="utf8")}
        print("LARGER_VIEW", op, split, "old", len(before_ids), "new", len(after_ids),
              "old_missing", len(before_ids - after_ids), "new_extra", len(after_ids - before_ids),
              "byte_identical", before.read_bytes() == after.read_bytes(), flush=True)
        if split == "candidate_validation" and before.read_bytes() != after.read_bytes():
            raise ValueError(f"Validation view changed: {op}")
print("UNFILLED_QUOTAS", json.dumps({k: v for k, v in m_new["selection_diagnostics"].items()
     if v["selected"] < v["requested"]}, ensure_ascii=False), flush=True)
