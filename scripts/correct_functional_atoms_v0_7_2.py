#!/usr/bin/env python3
"""Correct misleading CNN/DailyMail anonymization notes; preserve data and labels."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/processed/functional_atoms/v0.7.1"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.7.2"
CORRECTIONS = ROOT / "configs/data/metadata_corrections_v0_7_2.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    parent = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    correction = json.loads(CORRECTIONS.read_text(encoding="utf-8"))
    for name, expected in parent["artifacts_sha256"].items():
        if sha256(PARENT / name) != expected:
            raise ValueError(f"Parent artifact checksum mismatch: {name}")
    print("PARENT_CHECKSUMS_OK", flush=True)
    stage = Path(tempfile.mkdtemp(prefix=".v0.7.2-staging-", dir=OUTPUT.parent))
    counts = {}
    try:
        for folder in ("master", "final_test", "views", "review"):
            (stage / folder).mkdir()
        for name in ("master/candidate_train.jsonl", "master/candidate_validation.jsonl",
                     "final_test/references.jsonl", "review/samples.jsonl"):
            n = 0
            with (PARENT / name).open(encoding="utf-8") as src, \
                 (stage / name).open("w", encoding="utf-8", newline="\n") as dest:
                for line in src:
                    row = json.loads(line)
                    if row.get("source", {}).get("dataset_id") != correction["source_id"]:
                        dest.write(line)
                        continue
                    # Review samples omit quality and contain no anonymization claim.
                    if "quality" in row:
                        notes = row["quality"].get("notes", [])
                        row["quality"]["notes"] = [correction["corrected_note"] if "anonymiz" in x.lower() else x for x in notes]
                    n += 1
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[name] = n
        for name in ("final_test/requests.jsonl", "views/candidate_train_preference_preview.jsonl", "review/counts.json"):
            os.link(PARENT / name, stage / name)
        expected_counts = {"master/candidate_train.jsonl": 95428, "master/candidate_validation.jsonl": 12990,
                           "final_test/references.jsonl": 600}
        for name, expected in expected_counts.items():
            if counts[name] != expected:
                raise ValueError(f"Unexpected source count in {name}: {counts[name]}")
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): sha256(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = copy.deepcopy(parent)
        source = manifest["added_or_heldout_sources"][correction["source_id"]]
        source["license_note"] = correction["corrected_note"]
        manifest.update(version="v0.7.2", created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        parent_dataset="functional_atoms/v0.7.1", parent_manifest_sha256=sha256(PARENT / "manifest.json"),
                        parent_generator_sha256=parent["generator_sha256"], generator_sha256=sha256(Path(__file__)),
                        metadata_corrections_sha256=sha256(CORRECTIONS), metadata_corrected_record_counts=counts,
                        artifacts_sha256=artifacts)
        manifest["limits"] = [correction["issue"] if "news sources are anonymized" in x.lower() else x for x in manifest["limits"]]
        manifest["limits"].append("Version v0.7.2 corrects metadata only: task inputs, reference values, group membership and split counts are unchanged.")
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("CORRECTED_OUTPUT", OUTPUT, "RECORD_COUNTS", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
