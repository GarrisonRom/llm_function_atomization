#!/usr/bin/env python3
"""Make an immutable v0.7.1 curation patch without modifying v0.7 or its test."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/processed/functional_atoms/v0.7"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.7.1"
DECISIONS = ROOT / "configs/data/postbuild_quarantine_v0_7_1.json"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    parent_manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    decisions = json.loads(DECISIONS.read_text(encoding="utf-8"))
    excluded = {r["sample_id"] for r in decisions["decisions"] if r["decision"] == "exclude"}
    if not excluded or len(excluded) != len(decisions["decisions"]):
        raise ValueError("Expected distinct exclusion decisions")
    for name, digest in parent_manifest["artifacts_sha256"].items():
        if sha256(PARENT / name) != digest:
            raise ValueError(f"Parent artifact checksum mismatch: {name}")
    print("PARENT_CHECKSUMS_OK", flush=True)

    stage = Path(tempfile.mkdtemp(prefix=".v0.7.1-staging-", dir=OUTPUT.parent))
    found = {}
    try:
        for folder in ("master", "final_test", "views", "review"):
            (stage / folder).mkdir()
        counts = copy.deepcopy(parent_manifest["counts"])
        with (PARENT / "master/candidate_train.jsonl").open(encoding="utf-8") as source, \
             (stage / "master/candidate_train.jsonl").open("w", encoding="utf-8", newline="\n") as dest:
            for line in source:
                row = json.loads(line)
                sid = row["sample_id"]
                if sid not in excluded:
                    dest.write(line)
                    continue
                if sid in found:
                    raise ValueError(f"Duplicate quarantined sample: {sid}")
                found[sid] = row
                for field, value in (("by_split_operation", row["operation"]), ("by_split_function", row["function_id"]),
                                     ("by_split_language", row["language"]), ("by_split_source", row["source"]["dataset_id"])):
                    key = "candidate_train/" + value
                    counts[field][key] -= 1
        if set(found) != excluded:
            raise ValueError(f"Quarantined sample IDs missing from train: {sorted(excluded - set(found))}")
        for name in ("master/candidate_validation.jsonl", "final_test/requests.jsonl", "final_test/references.jsonl",
                     "views/candidate_train_preference_preview.jsonl"):
            with (PARENT / name).open(encoding="utf-8") as stream:
                for line in stream:
                    if json.loads(line).get("sample_id") in excluded:
                        raise ValueError(f"Quarantined training sample is unexpectedly present in {name}")
            os.link(PARENT / name, stage / name)
        sample_count = 0
        with (PARENT / "review/samples.jsonl").open(encoding="utf-8") as source, \
             (stage / "review/samples.jsonl").open("w", encoding="utf-8", newline="\n") as dest:
            for line in source:
                if json.loads(line)["sample_id"] not in excluded:
                    dest.write(line)
                    sample_count += 1
        counts["review_sample_count"] = sample_count
        counts["rejected_or_reserved"]["postbuild_assistant_quarantine"] = len(found)
        write_json(stage / "review/counts.json", counts)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): sha256(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = copy.deepcopy(parent_manifest)
        manifest.update(version="v0.7.1", created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        parent_dataset="functional_atoms/v0.7", parent_manifest_sha256=sha256(PARENT / "manifest.json"),
                        parent_generator_sha256=parent_manifest["generator_sha256"],
                        generator_sha256=sha256(Path(__file__)),
                        postbuild_quarantine_sha256=sha256(DECISIONS),
                        counts=counts, artifacts_sha256=artifacts)
        manifest["limits"].append("Four assistant-flagged samples are conservatively quarantined; this is not independent human validation of remaining samples.")
        manifest["limits"].append("Unchanged validation, test and preference artifacts are hard-linked to v0.7 and verified by SHA-256.")
        write_json(stage / "manifest.json", manifest)
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("CURATED_OUTPUT", OUTPUT, "EXCLUDED", len(found), "REVIEW_SAMPLES", sample_count, flush=True)


if __name__ == "__main__":
    main()
