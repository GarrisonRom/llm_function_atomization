#!/usr/bin/env python3
"""Freeze source-isolated intervention/probe pairs without looking at model outcomes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha
from scaled_common_v0_1 import config as scaled_config, load_scaled
from train_v0_1 import CONFIG as PILOT_CONFIG, load_pairs

CONFIG = ROOT / "configs/training/a1_scm_local_intervention_v0_1.json"


def config():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    if (cfg["operations"] != ["produce", "judge", "choose", "change"]
            or cfg["branches"] != ["F0", "A1", "F1", "A1T"]
            or not 0 < cfg["micro_pairs_per_operation"] <= cfg["pairs_per_operation"]
            or not 0 <= cfg["generation_pairs_per_operation"] <= cfg["pairs_per_operation"]
            or cfg["bootstrap_replicates"] < 100 or cfg["cpu_threads"] < 1
            or cfg["learning_rate"] <= 0 or cfg["temperature"] <= 0
            or cfg["max_grad_norm"] <= 0 or cfg["auxiliary_weight"] < 0):
        raise ValueError("Invalid SCM local intervention configuration")
    return cfg


def rank(cfg, domain, row):
    key = f"{cfg['selection_seed']}|{domain}|{row['pair_id']}"
    return hashlib.sha256(key.encode("utf8")).hexdigest()


def choose(cfg, groups, components, prohibited_keys, domain):
    selected, used_components = {}, set()
    for operation in cfg["operations"]:
        candidates = sorted(groups[operation], key=lambda row: rank(cfg, domain, row))
        chosen = []
        for row in candidates:
            component = components[row["pair_id"]]
            if component in used_components or prohibited_keys.intersection(row["source_group_keys"]):
                continue
            chosen.append(row)
            used_components.add(component)
            if len(chosen) == cfg["pairs_per_operation"]:
                break
        if len(chosen) != cfg["pairs_per_operation"]:
            raise ValueError(f"Insufficient disjoint source groups for {domain}/{operation}")
        selected[operation] = chosen
    return selected


def main():
    cfg = config()
    out = ROOT / cfg["output_dir"]
    dest = out / "selection.json"
    if dest.exists():
        raise FileExistsError(dest)
    scfg = scaled_config()
    train, train_components, train_meta = load_scaled(scfg, "candidate_train")
    dev, dev_components, dev_meta = load_scaled(scfg, "candidate_validation")
    pilot_cfg = json.loads(PILOT_CONFIG.read_text(encoding="utf8"))
    old_train = load_pairs(pilot_cfg, "candidate_train")
    pilot_keys = {key for rows in old_train.values() for row in rows for key in row["source_group_keys"]}
    train_keys = {key for rows in train.values() for row in rows for key in row["source_group_keys"]}
    dev_keys = {key for rows in dev.values() for row in rows for key in row["source_group_keys"]}
    if train_keys & dev_keys or pilot_keys & dev_keys:
        raise ValueError("Known train and probe group overlap")
    train_selected = choose(cfg, train, train_components, pilot_keys, "train")
    dev_selected = choose(cfg, dev, dev_components, pilot_keys | train_keys, "probe")
    checkpoint = ROOT / cfg["checkpoint_dir"]
    result = json.loads((checkpoint / "result.json").read_text(encoding="utf8"))
    adapter = checkpoint / "adapter"
    if result.get("status") != "complete" or result.get("method") != "F0" or result.get("config_sha256") != sha(PILOT_CONFIG):
        raise ValueError("Expected common pilot SFT checkpoint is missing or mismatched")
    checkpoint_hashes = {name: sha(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    selections = {}
    for op in cfg["operations"]:
        selections[op] = [{"train_pair_id": a["pair_id"], "probe_pair_id": b["pair_id"],
            "train_source_component": train_components[a["pair_id"]],
            "probe_source_component": dev_components[b["pair_id"]],
            "generate_outputs": index < cfg["generation_pairs_per_operation"]}
            for index, (a, b) in enumerate(zip(train_selected[op], dev_selected[op], strict=True))]
    metadata = {"status": "complete", "config_sha256": sha(CONFIG),
        "scaled_config_sha256": sha(ROOT / cfg["scaled_experiment_config"]),
        "train_data": train_meta, "probe_data": dev_meta,
        "checkpoint_result_sha256": sha(checkpoint / "result.json"), "checkpoint_adapter_sha256": checkpoint_hashes,
        "selected_pairs_per_operation": cfg["pairs_per_operation"],
        "known_training_and_probe_key_overlap": 0, "known_pilot_training_and_probe_key_overlap": 0,
        "training_selection_excludes_pilot_training_keys": True,
        "grouping": "Unique connected known source groups within train and within probe across all four operations.",
        "selection": "Deterministic hash ranking within each operation; chosen before measuring branch outcomes.",
        "items": selections, "limitations": cfg["limitations"]}
    out.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("A1_SCM_SELECTION_COMPLETE", json.dumps({"pairs": sum(map(len, selections.values())),
        "per_operation": cfg["pairs_per_operation"], "pilot_groups_excluded": len(pilot_keys)}), flush=True)


if __name__ == "__main__":
    main()
