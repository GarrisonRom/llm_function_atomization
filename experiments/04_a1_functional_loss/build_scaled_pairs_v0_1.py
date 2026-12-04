#!/usr/bin/env python3
"""Build larger source-group-isolated A1 pairs and audit every matching cell."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
sys.path.insert(0, str(ROOT / "experiments/03_scale_up"))
import audit_data_v0_1 as audit
import build_data_v0_1 as paired
import build_scale_data_v0_1 as project
from train_v0_1 import CONFIG as PILOT_CONFIG, load_pairs

CONFIG = ROOT / "configs/training/a1_scaled_pairs_v0_1.json"


def read_verified(path, manifest):
    info = manifest["files"][path.name]
    if paired.sha(path) != info["sha256"]:
        raise ValueError(f"Source file hash mismatch: {path}")
    with path.open(encoding="utf8") as handle:
        rows = [json.loads(line) for line in handle]
    if len(rows) != info["rows"]:
        raise ValueError(f"Source row count mismatch: {path}")
    return rows


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    output = ROOT / cfg["output_dir"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    source = ROOT / cfg["source_experiment"]
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    source_test_audit = json.loads((source / "test_group_audit_v0_2.json").read_text(encoding="utf8"))
    if (manifest.get("status") != "complete" or source_test_audit.get("status") != "complete" or
            source_test_audit.get("development_manifest_sha256") != paired.sha(manifest_path)):
        raise ValueError("Larger source data or its test-group audit is missing or stale")
    data_manifest_path = ROOT / cfg["dataset_manifest"]
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf8"))
    references = data_manifest_path.parent / "final_test/references.jsonl"
    expected_test_hash = data_manifest["test_artifacts_sha256"]["final_test/references.jsonl"]
    if paired.sha(references) != expected_test_hash or source_test_audit["test_references_sha256"] != expected_test_hash:
        raise ValueError("Frozen test-group metadata hash mismatch")
    test_groups, test_records = set(), 0
    with references.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            test_groups.update(row["group_keys"])
            test_records += 1
    del row
    natural = ROOT / cfg["natural_development"]
    natural_manifest = json.loads((natural / "manifest.json").read_text(encoding="utf8"))
    natural_groups = set()
    for operation in cfg["operations"]:
        for row in read_verified(natural / f"{operation}_candidate_validation.jsonl", natural_manifest):
            natural_groups.update(row["group_keys"])
    pilot_cfg = json.loads(PILOT_CONFIG.read_text(encoding="utf8"))
    pilot_train_groups = {group for rows in load_pairs(pilot_cfg, "candidate_train").values()
                          for row in rows for group in row["source_group_keys"]}
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("Missing EOS token")
    train_sources = {op: read_verified(source / f"{op}_candidate_train.jsonl", manifest)
                     for op in ("judge", "choose", "change")}
    source_hashes = {f"{op}_candidate_train.jsonl": manifest["files"][f"{op}_candidate_train.jsonl"]["sha256"]
                     for op in train_sources}
    selected, diagnostics = {}, {}
    quota = cfg["train_pairs_per_operation"]
    for op in cfg["operations"]:
        if op in ("produce", "judge"):
            pool = [row for row in train_sources["judge"] if row["stratum"] == "judge/table"]
            values, skipped = paired.select(pool, op, "candidate_train", quota, cfg, tokenizer)
        elif op == "choose":
            pool = [row for row in train_sources["choose"] if row["stratum"] == "choose/table"]
            values, skipped = paired.select(pool, op, "candidate_train", quota, cfg, tokenizer)
        else:
            codes, code_skips = paired.select([r for r in train_sources["change"] if r["stratum"] == "change/python"],
                op, "candidate_train", cfg["change_train_code_pairs"], cfg, tokenizer, "code")
            redact, redact_skips = paired.select([r for r in train_sources["change"] if r["stratum"].startswith("change/redact/")],
                op, "candidate_train", quota - cfg["change_train_code_pairs"], cfg, tokenizer, "redact")
            values, skipped = codes + redact, {"code": code_skips, "redact": redact_skips}
        if len(values) != quota:
            raise ValueError(f"Insufficient {op} training pairs: {len(values)}/{quota}")
        selected[("candidate_train", op)] = values
        diagnostics["candidate_train/" + op] = {"requested": quota, "selected": len(values), "skipped": skipped}
        print("A1_SCALED_BUILD_TRAIN", op, len(values), flush=True)
    train_groups = {group for (split, _), rows in selected.items() if split == "candidate_train"
                    for row in rows for group in row["source_group_keys"]}
    if train_groups & (natural_groups | test_groups):
        raise ValueError("Known scaled train overlap with natural development or held-out test groups")
    forbidden = train_groups | pilot_train_groups | test_groups
    component = ROOT / cfg["validation_component"]
    entry = next((x for x in data_manifest["train_and_validation_components"]
                  if x["split"] == "candidate_validation" and x["path"] == cfg["validation_component"]), None)
    if not entry or paired.sha(component) != entry["sha256"]:
        raise ValueError("Development component hash mismatch")
    validation_pools = collections.defaultdict(list)
    skipped_leak = 0
    with component.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            category = project.stratum(row)
            if row.get("candidate_split") != "candidate_validation":
                raise ValueError("Unexpected source split")
            if category not in ("judge/table", "choose/table", "change/python"):
                continue
            if not row.get("group_keys") or forbidden.intersection(row["group_keys"]):
                skipped_leak += 1
                continue
            converted = project.convert(row, category)
            if converted:
                validation_pools[category].append(converted)
    redaction_source = read_verified(source / "change_candidate_validation.jsonl", manifest)
    validation_pools["change/redact"] = [r for r in redaction_source if r["stratum"].startswith("change/redact/")
                                         and not forbidden.intersection(r["group_keys"])]
    target = cfg["validation_pairs_target_per_operation"]
    for op in cfg["operations"]:
        if op in ("produce", "judge"):
            values, skipped = paired.select(validation_pools["judge/table"], op, "candidate_validation", target, cfg, tokenizer)
        elif op == "choose":
            values, skipped = paired.select(validation_pools["choose/table"], op, "candidate_validation", target, cfg, tokenizer)
        else:
            codes, code_skips = paired.select(validation_pools["change/python"], op, "candidate_validation",
                cfg["change_validation_code_pairs"], cfg, tokenizer, "code")
            redact, redact_skips = paired.select(validation_pools["change/redact"], op, "candidate_validation",
                target - cfg["change_validation_code_pairs"], cfg, tokenizer, "redact")
            values, skipped = codes + redact, {"code": code_skips, "redact": redact_skips}
        if len(values) < cfg["validation_pairs_minimum_per_operation"]:
            raise ValueError(f"Insufficient {op} validation pairs: {len(values)}")
        selected[("candidate_validation", op)] = values
        diagnostics["candidate_validation/" + op] = {"requested": target, "selected": len(values), "skipped": skipped}
        print("A1_SCALED_BUILD_VALIDATION", op, len(values), flush=True)
    validation_groups = {group for (split, _), rows in selected.items() if split == "candidate_validation"
                         for row in rows for group in row["source_group_keys"]}
    if validation_groups & forbidden:
        raise ValueError("Known paired development overlap with training or held-out test groups")
    checks = collections.Counter()
    for (split, op), values in selected.items():
        for row in values:
            parsed = [audit.parse_input(op, view) for view in row["views"]]
            targets = [view["target"] for view in row["views"]]
            cells = [[audit.compliant(op, parsed[i], targets[j]) for j in (0, 1)] for i in (0, 1)]
            if cells != [[True, False], [False, True]] or not audit.controlled_change(op, *parsed):
                raise ValueError(f"Four-cell pair audit failed: {row['pair_id']}")
            checks[split + "/" + op] += 1
    output.mkdir(parents=True)
    data = output / "data"
    data.mkdir()
    files = {}
    for (split, op), values in sorted(selected.items()):
        path = data / f"{op}_{split}.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as handle:
            for row in values:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[path.name] = {"sha256": paired.sha(path), "pairs": len(values),
            "languages": dict(sorted(collections.Counter(r["language"] for r in values).items())),
            "variants": dict(sorted(collections.Counter(r["variant"] for r in values).items())),
            "sources": dict(sorted(collections.Counter(r["source"]["dataset_id"] for r in values).items()))}
    result = {"status": "complete", "experiment_id": cfg["experiment_id"], "config_sha256": paired.sha(CONFIG),
        "builder_sha256": paired.sha(Path(__file__)), "pair_builder_sha256": paired.sha(ROOT / "experiments/04_a1_functional_loss/build_data_v0_1.py"),
        "pair_audit_sha256": paired.sha(ROOT / "experiments/04_a1_functional_loss/audit_data_v0_1.py"),
        "source_manifest_sha256": paired.sha(manifest_path), "source_test_group_audit_sha256": paired.sha(source / "test_group_audit_v0_2.json"),
        "dataset_manifest_sha256": paired.sha(data_manifest_path), "validation_component_sha256": paired.sha(component),
        "natural_development_manifest_sha256": paired.sha(natural / "manifest.json"), "train_sources": source_hashes,
        "test_reference_sha256_for_group_audit_only": expected_test_hash, "test_group_records": test_records,
        "known_group_overlaps": {"scaled_train_and_natural_dev": 0, "scaled_train_and_test": 0,
            "paired_dev_and_scaled_or_pilot_train": 0, "paired_dev_and_test": 0},
        "known_overlap_with_natural_development": len(validation_groups & natural_groups),
        "validation_source_rows_excluded_for_group_overlap": skipped_leak,
        "four_cell_checked_pairs": dict(sorted(checks.items())), "diagnostics": diagnostics,
        "files": files, "limits": cfg["limitations"]}
    (data / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_SCALED_DATA_COMPLETE", json.dumps({name: info["pairs"] for name, info in files.items()}), flush=True)


if __name__ == "__main__":
    main()
