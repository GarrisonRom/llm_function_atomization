import json
from pathlib import Path

path = Path("data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl")
with path.open(encoding="utf8") as handle:
    row = json.loads(next(handle))
print("REQUEST_FIELDS", sorted(row), "HAS_GROUP_KEYS", bool(row.get("group_keys")), flush=True)
path = Path("data/processed/functional_atoms/v0.10.2/final_test/references.jsonl")
with path.open(encoding="utf8") as handle:
    row = json.loads(next(handle))
print("REFERENCE_METADATA_FIELDS", sorted(row), "HAS_GROUP_KEYS", bool(row.get("group_keys")), flush=True)
