#!/usr/bin/env python3
"""Build a separate, post-hoc NLFT stress test from frozen training pairs."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import build_scale_nlft_feedback_v0_1 as feedback
import eval_scale_v0_1 as evaluation
import pilot_nlft_train_v0_2 as nlft
import pilot_train_v0_1 as common

SOURCE = ROOT / "outputs/experiments/scale_four_operations_v0_2"
DEST = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/balanced_synthetic_nlft_protocol_v0_1.json"
QUOTAS = {"produce": {"number": 1024}, "judge": {"table_judge": 1024},
          "choose": {"table_choice": 512, "mcq": 512}, "change": {"python": 512, "redact": 512}}
SEED = "balanced-synthetic-nlft-v0-1"


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    pair_manifest = json.loads((SOURCE / "pair_data/manifest.json").read_text(encoding="utf8"))
    source_manifest = json.loads((SOURCE / "data/manifest.json").read_text(encoding="utf8"))
    if pair_manifest["status"] != "complete" or source_manifest["config_sha256"] != common.digest(CONFIG):
        raise ValueError("Source manifest or configuration mismatch")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    staged = DEST.parent / f".balanced_synthetic_nlft_staging_{uuid.uuid4().hex[:12]}"
    staged.mkdir(parents=True)
    files = {}; views = {}; skipped = collections.Counter()
    for operation, quotas in QUOTAS.items():
        source = SOURCE / "pair_data" / f"{operation}_train.jsonl"
        if common.digest(source) != pair_manifest["files"][source.name]["sha256"]:
            raise ValueError(f"Pair source hash mismatch: {operation}")
        candidates = [json.loads(line) for line in source.open(encoding="utf8")]
        candidates.sort(key=lambda row: hashlib.sha256((SEED + "|" + row["sample_id"]).encode()).hexdigest())
        counts = collections.Counter(); selected = []
        for row in candidates:
            kind = row["task_kind"]
            if kind not in quotas or counts[kind] >= quotas[kind]:
                continue
            if row["prompt_tokens"] > 430 or row["target_tokens"] > 180:
                skipped[(operation, kind, "length_filter")] += 1
                continue
            positive, negative = row["target"], row["rejected"]
            if not evaluation.score(row, positive)["proxy_success"] or evaluation.score(row, negative)["proxy_success"]:
                skipped[(operation, kind, "checker_disagreement")] += 1
                continue
            critique = feedback.feedback(row, negative)
            if positive.casefold() in critique.casefold():
                critique = "The proposed response fails the applicable task contract or source reference."
            pair = []
            for side, text, correct in (("reference", positive, True), ("synthetic_negative", negative, False)):
                item = {"case_id": row["sample_id"], "sample_id": row["sample_id"] + ":" + side,
                        "candidate": side, "instruction": row["instruction"], "output": text,
                        "standard_answer": positive, "correct": correct,
                        "judgment": None if correct else critique, "task_kind": kind,
                        "source_sample_id": row["sample_id"], "source": row["source"],
                        "assessment_source": "frozen_automatic_checker", "feedback_source": "program_template",
                        "human_review_status": "pending"}
                try:
                    nlft.make_triplet(tokenizer, item, cfg)
                except ValueError:
                    pair = []
                    skipped[(operation, kind, "nlft_triplet_too_long")] += 1
                    break
                pair.append(item)
            if len(pair) != 2:
                continue
            selected.extend(pair)
            counts[kind] += 1
            if all(counts[key] == target for key, target in quotas.items()):
                break
        if any(counts[key] != target for key, target in quotas.items()):
            raise ValueError(f"Insufficient balanced cases for {operation}: {dict(counts)}; staged at {staged}")
        if len({row["sample_id"] for row in selected}) != len(selected):
            raise ValueError("Duplicate generated response ID")
        folder = staged / "nlft_data" / operation
        folder.mkdir(parents=True)
        path = folder / "examples.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as handle:
            for item in selected:
                handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        meta = {"status": "complete", "operation": operation, "rows": len(selected),
                "unique_cases": len(selected) // 2, "correct": len(selected) // 2,
                "cases_by_task_kind": dict(counts), "examples_sha256": common.digest(path),
                "source_pairs_sha256": common.digest(source), "protocol_sha256": common.digest(PROTOCOL),
                "builder_sha256": common.digest(Path(__file__)),
                "limitations": ["Reference and synthetic rejected answers, not on-policy model samples.",
                                "Finite rule or source-label checks do not guarantee correctness.",
                                "Critiques are templates and may indirectly reveal the answer."]}
        write_json(folder / "manifest.json", meta)
        files[operation] = meta
        validation = SOURCE / "data" / f"{operation}_candidate_validation.jsonl"
        validation_meta = source_manifest["files"][validation.name]
        if common.digest(validation) != validation_meta["sha256"]:
            raise ValueError("Validation source hash mismatch")
        data_dir = staged / "data"
        data_dir.mkdir(exist_ok=True)
        shutil.copyfile(validation, data_dir / validation.name)
        if common.digest(data_dir / validation.name) != validation_meta["sha256"]:
            raise ValueError("Copied validation view hash mismatch")
        views[validation.name] = validation_meta
        print("BALANCED_DATA_OPERATION", operation, json.dumps(meta, ensure_ascii=False), flush=True)
    write_json(staged / "data/manifest.json", {"status": "complete", "config_sha256": common.digest(CONFIG),
               "source_manifest_sha256": common.digest(SOURCE / "data/manifest.json"), "files": views,
               "scope": "Unchanged candidate validation copies only; no test data included."})
    write_json(staged / "manifest.json", {"status": "complete", "protocol_sha256": common.digest(PROTOCOL),
               "pair_manifest_sha256": common.digest(SOURCE / "pair_data/manifest.json"),
               "config_sha256": common.digest(CONFIG), "operations": files,
               "skipped": [{"operation": k[0], "kind": k[1], "reason": k[2], "count": v}
                           for k, v in sorted(skipped.items())]})
    os.rename(staged, DEST)
    print("BALANCED_SYNTHETIC_NLFT_DATA_COMPLETE", DEST, flush=True)


if __name__ == "__main__":
    main()
