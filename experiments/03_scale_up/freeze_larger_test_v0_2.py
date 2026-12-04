#!/usr/bin/env python3
"""Reuse the existing frozen project test after checking the larger train groups."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/experiments/scale_four_operations_v0_1"
NEW = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/larger_scale_protocol_v0_3.json"
OPS = ("produce", "judge", "choose", "change")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    destination = NEW / "final_data"
    if destination.exists():
        raise FileExistsError(destination)
    prior = json.loads((OLD / "final_data/manifest.json").read_text(encoding="utf8"))
    train_manifest = json.loads((NEW / "data/manifest.json").read_text(encoding="utf8"))
    if train_manifest["config_sha256"] != sha(CONFIG):
        raise ValueError("Larger data/config mismatch")
    known_groups = set()
    for op in OPS:
        for split in ("candidate_train", "candidate_validation"):
            source = NEW / "data" / f"{op}_{split}.jsonl"
            if sha(source) != train_manifest["files"][source.name]["sha256"]:
                raise ValueError("Larger data hash mismatch")
            for line in source.open(encoding="utf8"):
                known_groups.update(json.loads(line)["group_keys"])
    artifacts = {}
    for op in OPS:
        source = OLD / "final_data" / f"{op}_final_test.jsonl"
        if sha(source) != prior["files"][source.name]["sha256"]:
            raise ValueError("Prior final test hash mismatch")
        with source.open(encoding="utf8") as handle:
            for line in handle:
                row = json.loads(line)
                if known_groups.intersection(row["group_keys"]):
                    raise ValueError(f"Test/development group overlap: {row['sample_id']}")
        artifacts[source.name] = prior["files"][source.name]
    for op in OPS:
        for method in ("sft", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl"):
            result = NEW / "adapters" / op / method / "result.json"
            if json.loads(result.read_text(encoding="utf8"))["status"] != "complete":
                raise ValueError(f"Incomplete model: {op}/{method}")
    conditions = {}
    for op in OPS:
        conditions[op] = ["sft", "sft_skill", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl"]
        policy = NEW / "adapters" / op / "ai_rl/result.json"
        gate = NEW / f"local_ai_reward_{op}/rl_gate.json"
        if policy.exists():
            if gate.exists() or json.loads(policy.read_text(encoding="utf8"))["status"] != "complete":
                raise ValueError(f"Conflicting AI gate for {op}")
            metrics = NEW / "evaluation" / op / "ai_rl/metrics.json"
            if json.loads(metrics.read_text(encoding="utf8"))["status"] != "complete":
                raise ValueError(f"AI validation not complete for {op}")
            conditions[op].append("ai_rl")
        elif not gate.exists() or json.loads(gate.read_text(encoding="utf8"))["status"] != "not_run":
            raise ValueError(f"AI gate status missing for {op}")
    destination.mkdir(parents=True)
    for filename in artifacts:
        shutil.copyfile(OLD / "final_data" / filename, destination / filename)
        if sha(destination / filename) != artifacts[filename]["sha256"]:
            raise ValueError("Copied test view hash mismatch")
    result = {"status": "complete", "config_sha256": sha(CONFIG), "protocol_sha256": sha(PROTOCOL),
              "source_final_manifest_sha256": sha(OLD / "final_data/manifest.json"),
              "larger_data_manifest_sha256": sha(NEW / "data/manifest.json"),
              "known_larger_development_test_group_intersection": 0, "conditions_by_operation": conditions,
              "files": artifacts, "limitations": ["Same project test view as v0.1; earlier assistants inspected a sample of test references.",
                  "Known-group checks do not rule out semantic duplicates or pretraining exposure.",
                  "Natural language explanations and reference labels are not comprehensively human reviewed."]}
    (destination / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("LARGER_TEST_FROZEN", json.dumps(conditions), flush=True)


if __name__ == "__main__":
    main()
