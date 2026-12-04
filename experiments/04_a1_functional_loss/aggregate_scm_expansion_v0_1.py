#!/usr/bin/env python3
"""Combine the original and added source components exactly once."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_scm_expansion_v0_1.json"


def read_records(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    parent_cfg = json.loads((ROOT / cfg["parent_local_config"]).read_text(encoding="utf8"))
    precision = json.loads((ROOT / cfg["parent_precision_config"]).read_text(encoding="utf8"))
    root = ROOT / cfg["output_dir"]
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    parent_result_path = ROOT / cfg["parent_result"]
    addition_result_path = root / "additional/result.json"
    parent = json.loads(parent_result_path.read_text(encoding="utf8"))
    added = json.loads(addition_result_path.read_text(encoding="utf8"))
    old_path = parent_result_path.parent / "interventions.jsonl"
    new_path = addition_result_path.parent / "interventions.jsonl"
    if (selection["status"] != "complete" or selection["config_sha256"] != sha(CONFIG)
            or parent["status"] != "complete" or parent["mode"] != "main"
            or parent["config_sha256"] != sha(ROOT / cfg["parent_precision_config"])
            or parent["selection_sha256"] != sha(ROOT / cfg["parent_selection"])
            or parent["intervention_records_sha256"] != sha(old_path)
            or added["status"] != "complete" or added["mode"] != "additional"
            or added["config_sha256"] != sha(CONFIG) or added["selection_sha256"] != sha(selection_path)
            or added["intervention_records_sha256"] != sha(new_path)
            or added["precision_config_sha256"] != sha(ROOT / cfg["parent_precision_config"])
            or parent["checkpoint_param_sha256"] != added["checkpoint_param_sha256"]
            or parent["dtype"] != added["dtype"] or parent["optimizer"] != added["optimizer"]):
        raise ValueError("Parent and expansion provenance or experimental conditions mismatch")
    rows = {}
    for origin, path in (("original", old_path), ("additional", new_path)):
        for row in read_records(path):
            item = row["selection"]
            key = (row["operation"], item["train_pair_id"], item["probe_pair_id"])
            if key in rows or set(row["branches"]) != set(precision["branches"]):
                raise ValueError("Duplicate pair or unexpected branch set")
            rows[key] = (origin, row)
    expected = cfg["target_pairs_per_operation"] * len(parent_cfg["operations"])
    if len(rows) != expected:
        raise ValueError(f"Wrong number of unique pairs: {len(rows)} vs {expected}")
    combined = []
    old_count = cfg["existing_pairs_per_operation"]
    for op in parent_cfg["operations"]:
        if len(selection["items"][op]) != cfg["target_pairs_per_operation"]:
            raise ValueError("Unexpected frozen selection size")
        for position, item in enumerate(selection["items"][op]):
            key = (op, item["train_pair_id"], item["probe_pair_id"])
            origin, row = rows.pop(key)
            if origin != ("original" if position < old_count else "additional") or row["selection"] != item:
                raise ValueError("Selection or original/addition partition mismatch")
            combined.append(dict(row, combined_origin=origin))
    if rows:
        raise ValueError("Extra records outside the selection")
    dest = root / "combined"
    if dest.exists():
        raise FileExistsError("Preserving existing combined results")
    dest.mkdir(parents=True)
    data_path = dest / "interventions.jsonl"
    with data_path.open("x", encoding="utf8", newline="\n") as stream:
        for row in combined:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    result = {"status": "complete", "mode": "combined", "pairs": len(combined),
        "pairs_per_operation": cfg["target_pairs_per_operation"], "config_sha256": sha(CONFIG),
        "selection_sha256": sha(selection_path), "intervention_records_sha256": sha(data_path),
        "parent_result_sha256": sha(parent_result_path), "parent_records_sha256": sha(old_path),
        "additional_result_sha256": sha(addition_result_path), "additional_records_sha256": sha(new_path),
        "common_checkpoint_param_sha256": parent["checkpoint_param_sha256"],
        "original_pairs_per_operation": old_count, "additional_pairs_per_operation": cfg["target_pairs_per_operation"] - old_count,
        "script_sha256": sha(Path(__file__)), "limitations": cfg["limitations"]}
    with (dest / "result.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("A1_SCM_COMBINED_COMPLETE", json.dumps({"pairs": len(combined),
        "per_operation": cfg["target_pairs_per_operation"]}), flush=True)


if __name__ == "__main__":
    main()
