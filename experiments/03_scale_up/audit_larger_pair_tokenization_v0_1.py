#!/usr/bin/env python3
"""Check the frozen larger-run pair inputs against the actual DPO tokenizer.

This is a CPU preflight.  It does not modify training data, checkpoints, or the
existing training and test protocols.  A successful run only proves the input
contract checked below; it does not validate the semantic quality of a pair.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as trainer
from transformers import AutoTokenizer

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
DEST = OUTPUT / "pair_data/tokenization_preflight_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_atomic(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    fd, name = tempfile.mkstemp(prefix=".pair_preflight_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Atomic creation prevents overwriting a concurrently created result.
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main() -> None:
    if DEST.exists():
        raise FileExistsError(DEST)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    data_manifest_path = OUTPUT / "data/manifest.json"
    pair_manifest_path = OUTPUT / "pair_data/manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf8"))
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf8"))
    if data_manifest.get("status") != "complete" or pair_manifest.get("status") != "complete":
        raise ValueError("A required manifest is not complete")
    if data_manifest["config_sha256"] != sha(CONFIG):
        raise ValueError("Training config does not match the data manifest")
    if pair_manifest["source_manifest_sha256"] != sha(data_manifest_path):
        raise ValueError("Pair source manifest mismatch")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = {}
    errors = []
    for operation in OPS:
        source = OUTPUT / "data" / f"{operation}_candidate_train.jsonl"
        pairs = OUTPUT / "pair_data" / f"{operation}_train.jsonl"
        if sha(source) != data_manifest["files"][source.name]["sha256"]:
            raise ValueError(f"Training source hash mismatch: {operation}")
        if sha(pairs) != pair_manifest["files"][pairs.name]["sha256"]:
            raise ValueError(f"Preference pair hash mismatch: {operation}")
        source_rows = {}
        with source.open(encoding="utf8") as handle:
            for line in handle:
                row = json.loads(line)
                sample_id = row["sample_id"]
                if sample_id in source_rows:
                    raise ValueError(f"Duplicate source sample ID: {operation}/{sample_id}")
                source_rows[sample_id] = row
        counts = collections.Counter()
        seen = set()
        longest = {"chosen": 0, "rejected": 0}
        with pairs.open(encoding="utf8") as handle:
            for line in handle:
                row = json.loads(line)
                sample_id = row["sample_id"]
                counts["rows"] += 1
                failures = []
                if sample_id in seen:
                    failures.append("duplicate_pair_sample_id")
                seen.add(sample_id)
                if source_rows.get(sample_id) != row:
                    failures.append("pair_not_identical_to_train_row")
                chosen, rejected = row.get("target"), row.get("rejected")
                if not isinstance(chosen, str) or not chosen or not isinstance(rejected, str) or not rejected:
                    failures.append("missing_or_nonstring_answer")
                elif chosen == rejected:
                    failures.append("identical_answers")
                else:
                    for label, answer in (("chosen", chosen), ("rejected", rejected)):
                        try:
                            encoded = trainer.tokenized(tokenizer, row, answer, cfg)
                            length = len(encoded["input_ids"])
                            longest[label] = max(longest[label], length)
                            counts[f"{label}_at_total_limit"] += length == cfg["max_total_tokens"]
                        except ValueError as error:
                            failures.append(f"{label}_tokenization: {error}")
                if failures:
                    counts["invalid_rows"] += 1
                    errors.append({"operation": operation, "sample_id": sample_id, "reasons": failures})
        expected = pair_manifest["files"][pairs.name]["rows"]
        if counts["rows"] != expected:
            errors.append({"operation": operation, "sample_id": None,
                           "reasons": [f"row_count_mismatch: {counts['rows']} != {expected}"]})
        results[operation] = {"counts": dict(counts), "longest_total_tokens": longest,
                              "pair_sha256": sha(pairs), "source_sha256": sha(source)}
        print("PAIR_TOKENIZATION_PREFLIGHT", operation, json.dumps(results[operation]), flush=True)

    report = {"status": "complete", "passed": not errors, "operations": results, "invalid_records": errors,
              "config_sha256": sha(CONFIG), "data_manifest_sha256": sha(data_manifest_path),
              "pair_manifest_sha256": sha(pair_manifest_path), "script_sha256": sha(Path(__file__)),
              "trainer_sha256": sha(Path(trainer.__file__)), "model": cfg["model"],
              "limits": {"max_prompt_tokens": cfg["max_prompt_tokens"], "max_total_tokens": cfg["max_total_tokens"]},
              "scope": ["Checks exact pair linkage, IDs, basic answer fields, and chosen/rejected tokenization with the trainer's function.",
                        "Does not independently validate preference labels, semantic correctness, runtime memory, or model quality."]}
    save_atomic(DEST, report)
    print("PAIR_TOKENIZATION_PREFLIGHT_RESULT", json.dumps({"passed": report["passed"], "invalid": len(errors),
                                                             "report": str(DEST)}, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
