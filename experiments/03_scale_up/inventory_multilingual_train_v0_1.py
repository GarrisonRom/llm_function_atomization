#!/usr/bin/env python3
"""Count available non-English training candidates by task and source."""
import collections
import hashlib
import json
from pathlib import Path

root = Path.cwd()
dataset = root / "data/processed/functional_atoms/v0.10.2/manifest.json"
destination = root / "outputs/experiments/scale_four_operations_v0_2/multilingual_candidate_inventory_v0_1.json"
if destination.exists():
    raise FileExistsError(destination)
manifest = json.loads(dataset.read_text(encoding="utf8"))
counts = collections.Counter(); source_details = []
for component in manifest["train_and_validation_components"]:
    if component["split"] != "candidate_train":
        continue
    source = root / component["path"]
    digest = hashlib.sha256()
    rows = 0
    with source.open("rb") as handle:
        for line in handle:
            digest.update(line)
            row = json.loads(line)
            language = row.get("language", "und")
            if language not in ("en", "und"):
                key = (row.get("operation", "unknown"), row.get("function_id", "unknown"), language,
                       row.get("source", {}).get("dataset_id", "unknown"))
                counts[key] += 1
            rows += 1
    if digest.hexdigest() != component["sha256"]:
        raise ValueError(f"Source hash mismatch: {source}")
    source_details.append({"path": component["path"], "sha256": digest.hexdigest(), "rows": rows})
result = {"status": "complete", "inputs": source_details,
          "non_english_candidates": [{"operation": key[0], "function_id": key[1], "language": key[2],
                                      "source": key[3], "rows": count}
                                     for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))],
          "limitations": ["Counts are candidate records, not independently verified labels or approved additional training data.",
                          "Rows may contain related variants; counts do not equal independent source groups.",
                          "The current experiment's conversion only supports a subset of these task types.",
                          "Only candidate-train components were read; validation and test records were not used."]}
destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("MULTILINGUAL_TRAIN_INVENTORY", json.dumps(result["non_english_candidates"][:40], ensure_ascii=False), flush=True)
