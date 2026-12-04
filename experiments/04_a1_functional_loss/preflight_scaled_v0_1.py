#!/usr/bin/env python3
"""Perform CPU-only eligibility checks before the longer GPU experiment."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from expanded_common_v0_1 import load_development, read_cfg
from scaled_common_v0_1 import CONFIG, config, load_scaled
from train_v0_1 import encode_pair, epoch_order


def main():
    cfg = config()
    dest = ROOT / cfg["output_dir"] / "preflight.json"
    if dest.exists():
        raise FileExistsError(dest)
    train, _, train_meta = load_scaled(cfg, "candidate_train")
    paired, _, paired_meta = load_scaled(cfg, "candidate_validation")
    natural, _, natural_meta = load_development(read_cfg())
    train_keys = {key for rows in train.values() for row in rows for key in row["source_group_keys"]}
    pair_keys = {key for rows in paired.values() for row in rows for key in row["source_group_keys"]}
    natural_keys = {key for rows in natural.values() for row in rows for key in row["group_keys"]}
    if train_keys & (pair_keys | natural_keys):
        raise ValueError("Known training-source overlap with at least one development set")
    if len({len(train[op]) for op in cfg["operations"]}) != 1:
        raise ValueError("Unequal training quotas across functions")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    for split, groups in (("train", train), ("paired_development", paired)):
        for op in cfg["operations"]:
            for row in groups[op]:
                encode_pair(tokenizer, row, cfg)
            print("A1_SCALE_PREFLIGHT_GROUP", split, op, len(groups[op]), flush=True)
    order_sizes = [len(epoch_order(train, seed, epoch, cfg["operations"]))
                   for seed in cfg["seeds"] for epoch in range(cfg["epochs"])]
    if not order_sizes or any(n % cfg["gradient_accumulation_pairs"] for n in order_sizes):
        raise ValueError("Pair count does not divide gradient accumulation")
    result = {"status": "complete", "config_sha256": sha(CONFIG), "train": train_meta,
              "paired_development": paired_meta, "broad_development": natural_meta,
              "known_train_paired_overlap": len(train_keys & pair_keys),
              "known_train_broad_overlap": len(train_keys & natural_keys),
              "known_paired_broad_key_overlap": len(pair_keys & natural_keys),
              "samples_tokenized": train_meta["rows"] + paired_meta["rows"],
              "optimizer_steps_per_model": sum(order_sizes[:cfg["epochs"]]) // cfg["gradient_accumulation_pairs"],
              "limitations": cfg["limitations"]}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("A1_SCALE_PREFLIGHT_COMPLETE", json.dumps({"train_pairs": train_meta["rows"],
        "paired_validation_pairs": paired_meta["rows"], "broad_validation_rows": natural_meta["rows"],
        "optimizer_steps_per_model": result["optimizer_steps_per_model"]}), flush=True)


if __name__ == "__main__":
    main()
