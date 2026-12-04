#!/usr/bin/env python3
"""Freeze additional synthetic Choose validation groups for Skill composition."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import build_scale_data_v0_1 as builder
import eval_scale_composition_v0_1 as composition
import eval_scale_v0_1 as evaluation

DATASET = ROOT / "data/processed/functional_atoms/v0.10.2"
LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2"
OUTPUT = ROOT / "outputs/experiments/expanded_skill_composition_v0_1"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/expanded_skill_composition_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")
MAX_CASES = 1000
SEED = "expanded-skill-composition-20261115-v1"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    dest = OUTPUT / "data"
    if dest.exists():
        raise FileExistsError(dest)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    dataset = json.loads((DATASET / "manifest.json").read_text(encoding="utf8"))
    existing = json.loads((LARGER / "data/manifest.json").read_text(encoding="utf8"))
    if existing["status"] != "complete" or existing["config_sha256"] != sha(CONFIG):
        raise ValueError("Existing development manifest or config is incomplete")
    protected = set()
    for operation in OPS:
        for split in ("candidate_train", "candidate_validation"):
            path = LARGER / "data" / f"{operation}_{split}.jsonl"
            if sha(path) != existing["files"][path.name]["sha256"]:
                raise ValueError(f"Development file hash mismatch: {path}")
            for line in path.open(encoding="utf8"):
                protected.update(json.loads(line)["group_keys"])
    test_path = DATASET / "final_test/references.jsonl"
    if sha(test_path) != dataset["test_artifacts_sha256"]["final_test/references.jsonl"]:
        raise ValueError("Project test identifiers file hash mismatch")
    test_group_count = 0
    for line in test_path.open(encoding="utf8"):
        # The record is parsed, but only group identifiers are used or retained.
        protected.update(json.loads(line)["group_keys"])
        test_group_count += 1
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    candidates = []
    source_info = []
    counts = collections.Counter()
    for component in dataset["train_and_validation_components"]:
        if component["split"] != "candidate_validation":
            continue
        path = ROOT / component["path"]
        if sha(path) != component["sha256"]:
            raise ValueError(f"Candidate validation source hash mismatch: {path}")
        source_info.append({"path": component["path"], "sha256": component["sha256"]})
        for line in path.open(encoding="utf8"):
            row = json.loads(line)
            if row.get("candidate_split") != "candidate_validation":
                raise ValueError("Unexpected source split")
            if row.get("function_id") != "multi_constraint_choice_or_abstain":
                continue
            counts["raw_table_cases"] += 1
            keys = row.get("group_keys")
            if not keys or protected.intersection(keys):
                counts["excluded_existing_group"] += 1
                continue
            item = builder.convert(row, "choose/table")
            if item is None or item.get("operation") != "choose":
                counts["invalid_conversion"] += 1
                continue
            chat = tokenizer.apply_chat_template([{"role": "user", "content": item["instruction"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompt_tokens = len(tokenizer.encode(chat, add_special_tokens=False))
            target_tokens = len(tokenizer.encode(item["target"], add_special_tokens=False)) + 1
            if (prompt_tokens > cfg["max_prompt_tokens"] or target_tokens > cfg["max_target_tokens"] or
                    prompt_tokens + target_tokens > cfg["max_total_tokens"]):
                counts["excluded_token_limit"] += 1
                continue
            if (not evaluation.score(item, item["target"])["proxy_success"] or
                    not evaluation.skill_check(item, item["target"])[0] or composition.make_preflight(item) is None):
                raise ValueError(f"Reference or preflight disagrees with input checker: {item['sample_id']}")
            item["prompt_tokens"] = prompt_tokens
            item["target_tokens"] = target_tokens
            rank = hashlib.sha256((SEED + "|" + item["sample_id"]).encode("utf8")).hexdigest()
            candidates.append((rank, item))
    selected = []
    selected_ids = set()
    selected_groups = set()
    for _, row in sorted(candidates, key=lambda item: item[0]):
        if row["sample_id"] in selected_ids or selected_groups.intersection(row["group_keys"]):
            counts["excluded_duplicate_id_or_group"] += 1
            continue
        selected.append(row)
        selected_ids.add(row["sample_id"])
        selected_groups.update(row["group_keys"])
        if len(selected) == MAX_CASES:
            break
    if not selected:
        raise ValueError("No eligible additional validation groups")
    dest.mkdir(parents=True)
    path = dest / "choose_candidate_validation.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {"status": "complete", "seed": SEED, "requested_maximum": MAX_CASES, "selected": len(selected),
              "shortfall": MAX_CASES - len(selected), "selection_counts": dict(counts),
              "source_components": source_info, "test_record_count_for_group_ids_only": test_group_count,
              "known_group_intersection_with_existing_or_test": len(selected_groups.intersection(protected)),
              "dataset_manifest_sha256": sha(DATASET / "manifest.json"),
              "larger_manifest_sha256": sha(LARGER / "data/manifest.json"), "config_sha256": sha(CONFIG),
              "protocol_sha256": sha(PROTOCOL), "builder_sha256": sha(Path(__file__)),
              "files": {path.name: {"rows": len(selected), "sha256": sha(path)}},
              "limitations": ["Project test JSON records were parsed but only group IDs were accessed or retained.",
                              "Automatic reference checks do not establish natural-language or human-judged quality.",
                              "Known group IDs do not exclude paraphrases or pretraining exposure.",
                              "This is a post-hoc synthetic development view, not a fresh blind final test."]}
    with (dest / "manifest.json").open("x", encoding="utf8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("EXPANDED_SKILL_DATA_COMPLETE", json.dumps({"selected": len(selected), "counts": dict(counts),
                                                       "shortfall": report["shortfall"]}), flush=True)


if __name__ == "__main__":
    main()
