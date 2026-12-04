#!/usr/bin/env python3
"""Preflight the frozen v0.2 SFT inputs with the actual trainer tokenizer.

This CPU-only audit reads candidate training and validation records. It never
opens project test samples or loads model weights, and it does not change any
training data, model, protocol, or score.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as trainer
from transformers import AutoTokenizer

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
DEST = OUTPUT / "data/sft_tokenization_preflight_v0_1.json"
OPS = ("produce", "judge", "choose", "change")
SPLITS = ("candidate_train", "candidate_validation")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_new(path, report):
    if path.exists():
        raise FileExistsError(path)
    fd, name = tempfile.mkstemp(prefix=".sft_preflight_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    manifest_path = OUTPUT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if manifest.get("status") != "complete" or manifest["config_sha256"] != sha(CONFIG):
        raise ValueError("Incomplete data manifest or configuration mismatch")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    error_count = 0
    errors = []
    seen = {split: set() for split in SPLITS}
    groups = {split: set() for split in SPLITS}
    results = {}
    for split in SPLITS:
        for op in OPS:
            source = OUTPUT / "data" / f"{op}_{split}.jsonl"
            expected = manifest["files"][source.name]
            digest = sha(source)
            if digest != expected["sha256"]:
                raise ValueError(f"File hash mismatch: {source.name}")
            counts = collections.Counter()
            by_language = collections.Counter()
            max_prompt = max_target = max_total = 0
            with source.open(encoding="utf8") as handle:
                for number, line in enumerate(handle, 1):
                    row = json.loads(line)
                    sample_id = row.get("sample_id")
                    reasons = []
                    counts["rows"] += 1
                    by_language[row.get("language", "und")] += 1
                    if not isinstance(sample_id, str) or not sample_id:
                        reasons.append("missing_sample_id")
                    elif sample_id in seen[split]:
                        reasons.append("duplicate_id_in_split")
                    else:
                        seen[split].add(sample_id)
                    if row.get("operation") != op:
                        reasons.append("wrong_operation")
                    if not row.get("instruction") or not row.get("target"):
                        reasons.append("empty_instruction_or_target")
                    if not isinstance(row.get("source"), dict) or not row["source"].get("dataset_id"):
                        reasons.append("missing_source_dataset_id")
                    if not isinstance(row.get("group_keys"), list) or not row["group_keys"]:
                        reasons.append("missing_group_keys")
                    else:
                        groups[split].update(row["group_keys"])
                    try:
                        encoded = trainer.tokenized(tokenizer, row, row["target"], cfg)
                        prompt_len = encoded["prompt_len"]
                        total_len = len(encoded["input_ids"])
                        target_len = total_len - prompt_len
                        max_prompt = max(max_prompt, prompt_len)
                        max_target = max(max_target, target_len)
                        max_total = max(max_total, total_len)
                        if row.get("prompt_tokens") != prompt_len or row.get("target_tokens") != target_len:
                            reasons.append("stored_length_mismatch")
                        if target_len > cfg["max_target_tokens"]:
                            reasons.append("target_over_limit")
                        if encoded["labels"][:prompt_len] != [-100] * prompt_len:
                            reasons.append("prompt_labels_not_masked")
                        if encoded["labels"][prompt_len:] != encoded["input_ids"][prompt_len:]:
                            reasons.append("target_labels_mismatch")
                        if encoded["input_ids"][-1] != tokenizer.eos_token_id:
                            reasons.append("missing_eos")
                    except (KeyError, TypeError, ValueError) as exc:
                        reasons.append(f"tokenization_error: {type(exc).__name__}: {exc}")
                    if reasons:
                        error_count += 1
                        counts["invalid_rows"] += 1
                        if len(errors) < 50:
                            errors.append({"file": source.name, "line": number, "sample_id": sample_id,
                                           "reasons": reasons})
            if counts["rows"] != expected["rows"]:
                raise ValueError(f"Row count mismatch: {source.name}")
            result = {"rows": counts["rows"], "invalid_rows": counts["invalid_rows"],
                      "languages": dict(sorted(by_language.items())), "max_prompt_tokens": max_prompt,
                      "max_target_tokens": max_target, "max_total_tokens": max_total, "sha256": digest}
            results[f"{split}/{op}"] = result
            print("SFT_TOKENIZATION_PREFLIGHT", split, op, json.dumps(result), flush=True)
    duplicate_ids = seen["candidate_train"] & seen["candidate_validation"]
    overlap = groups["candidate_train"] & groups["candidate_validation"]
    passed = error_count == 0 and not duplicate_ids and not overlap
    report = {"status": "complete", "passed": passed, "records_with_errors": error_count,
              "first_50_errors": errors, "train_validation_id_overlap": len(duplicate_ids),
              "train_validation_known_group_overlap": len(overlap), "files": results,
              "config_sha256": sha(CONFIG), "data_manifest_sha256": sha(manifest_path),
              "trainer_sha256": sha(Path(trainer.__file__)), "script_sha256": sha(Path(__file__)),
              "elapsed_seconds": round(time.perf_counter() - start, 2),
              "scope": ["Actual trainer tokenization, masking, lengths, source IDs and known group separation.",
                        "No semantic label, license, GPU memory, or quality verification.",
                        "Does not inspect project final-test records."]}
    save_new(DEST, report)
    print("SFT_TOKENIZATION_PREFLIGHT_RESULT", json.dumps({"passed": passed, "invalid_rows": error_count,
          "id_overlap": len(duplicate_ids), "group_overlap": len(overlap), "report": str(DEST)}), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
