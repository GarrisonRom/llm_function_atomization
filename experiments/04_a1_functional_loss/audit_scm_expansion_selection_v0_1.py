"""Inspect frozen expansion membership, source uniqueness and data composition."""
from collections import Counter
import hashlib
import json
import sys
import time
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "experiments/04_a1_functional_loss"))
from scaled_common_v0_1 import config as scaled_config, load_scaled

output = root / "outputs/experiments/a1_scm_expansion_v0_1"
selection_path = output / "selection.json"
selection = json.loads(selection_path.read_text(encoding="utf8"))
train, train_map, _ = load_scaled(scaled_config(), "candidate_train")
dev, dev_map, _ = load_scaled(scaled_config(), "candidate_validation")
by_train = {row["pair_id"]: row for rows in train.values() for row in rows}
by_dev = {row["pair_id"]: row for rows in dev.values() for row in rows}
seen_train, seen_dev, counts = set(), set(), {}
for operation, items in selection["items"].items():
    portions = {"all": items, "original": items[:selection["existing_pairs_per_operation"]],
                "additional": items[selection["existing_pairs_per_operation"]:]}
    counts[operation] = {}
    for name, subset in portions.items():
        counts[operation][name] = {"pairs": len(subset), "generated_pairs": sum(item["generate_outputs"] for item in subset),
            "train_variant": dict(Counter(by_train[item["train_pair_id"]]["variant"] for item in subset)),
            "probe_variant": dict(Counter(by_dev[item["probe_pair_id"]]["variant"] for item in subset)),
            "train_language": dict(Counter(by_train[item["train_pair_id"]]["language"] for item in subset)),
            "probe_language": dict(Counter(by_dev[item["probe_pair_id"]]["language"] for item in subset))}
    for item in items:
        a, b = by_train[item["train_pair_id"]], by_dev[item["probe_pair_id"]]
        if (a["operation"] != operation or b["operation"] != operation
                or train_map[a["pair_id"]] != item["train_source_component"]
                or dev_map[b["pair_id"]] != item["probe_source_component"]
                or set(a["source_group_keys"]) & set(b["source_group_keys"])
                or item["train_source_component"] in seen_train or item["probe_source_component"] in seen_dev):
            raise ValueError("Invalid or repeated known-source selection")
        seen_train.add(item["train_source_component"])
        seen_dev.add(item["probe_source_component"])
train_keys = {key for op in train.values() for row in op for key in row["source_group_keys"]}
dev_keys = {key for op in dev.values() for row in op for key in row["source_group_keys"]}
if train_keys & dev_keys:
    raise ValueError("Known training and development source keys overlap")
report = {"status": "complete", "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
    "unique_train_components": len(seen_train), "unique_probe_components": len(seen_dev),
    "known_train_probe_key_overlap": len(train_keys & dev_keys), "operations": counts,
    "audited_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "limitations": ["Source group keys and connected components detect only known lineage, not every semantic duplicate or shared template.",
                    "Counts and rule-based data checks are not independent human verification of task references."]}
path = output / "selection_audit_v0_1.json"
with path.open("x", encoding="utf8") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print("A1_SCM_EXPANSION_AUDIT", json.dumps(report, ensure_ascii=False), flush=True)
