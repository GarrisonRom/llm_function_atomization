#!/usr/bin/env python3
"""Quarantine poorly grounded response pairs after source inspection."""
from __future__ import annotations

import collections
import datetime
import hashlib
import heapq
import json
import os
from pathlib import Path
import tempfile

import build_functional_atoms_review_v0_3 as base

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/processed/functional_atoms/v0.9"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.9.1"
POLICY = ROOT / "configs/data/response_source_curation_v0_9_1.json"
SEED = "functional-atoms-grounded-response-review-2026-11-15"


def rank(value):
    return int(hashlib.sha256((SEED + value).encode("utf-8")).hexdigest(), 16)


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    parent = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    for name, expected in parent["artifacts_sha256"].items():
        if base.file_hash(PARENT / name) != expected:
            raise ValueError(f"Parent artifact checksum mismatch: {name}")
    metadata = base.load_source(ROOT, "halueval_mirror", ["qa/data-00000-of-00001.parquet", "dialogue/data-00000-of-00001.parquet"])
    deny = {(x["source_file"], x["source_row_index"]) for x in policy["explicitly_excluded_source_records"]}
    allowed = set()
    source_filter = collections.Counter()
    rel = "qa/data-00000-of-00001.parquet"
    for pos, row in base.parquet_rows(ROOT / "data/raw/halueval_mirror" / rel):
        material = base.normalized(row.get("knowledge") or "")
        chosen = base.normalized(row.get("right_answer") or "")
        rejected = base.normalized(row.get("hallucinated_answer") or "")
        if (rel, pos) in deny:
            source_filter["explicit_exclusion"] += 1
        elif chosen and rejected and chosen in material and rejected not in material:
            allowed.add((rel, pos))
            source_filter["qa_passes_literal_screen"] += 1
        else:
            source_filter["qa_fails_literal_screen"] += 1

    def keep(source):
        return source["dataset_id"] != "halueval_mirror" or (source["source_file"], source["source_row_index"]) in allowed

    stage = Path(tempfile.mkdtemp(prefix=".v0.9.1-staging-", dir=OUTPUT.parent))
    ids, group_splits, counts, samples, excluded = set(), {}, collections.Counter(), collections.defaultdict(list), collections.Counter()
    try:
        for folder in ("master", "final_test", "views", "review"):
            (stage / folder).mkdir()
        streams = {key: (stage / rel).open("w", encoding="utf-8", newline="\n") for key, rel in {
            "candidate_train": "master/candidate_train.jsonl", "candidate_validation": "master/candidate_validation.jsonl",
            "requests": "final_test/requests.jsonl", "references": "final_test/references.jsonl",
            "preferences": "views/candidate_train_preference_preview.jsonl"}.items()}

        def remember(row, split):
            sid = row["sample_id"]
            if sid in ids:
                raise ValueError(f"Duplicate sample ID: {sid}")
            ids.add(sid)
            for group in row["group_keys"]:
                prior = group_splits.setdefault(group, split)
                if prior != split:
                    raise ValueError(f"Known group crossed splits: {group}")
            counts[(split, row["operation"], row["function_id"], row["language"], row["source"]["dataset_id"])] += 1

        def note(row):
            if row["source"]["dataset_id"] == "halueval_mirror":
                row["quality"]["notes"].append("Literal answer-in-material screening does not prove the answer addresses the question or that the alternative is false.")

        for split in ("candidate_train", "candidate_validation"):
            print("CURATE", split, flush=True)
            with (PARENT / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if not keep(row["source"]):
                        excluded[(split, row["source"]["source_file"].split("/")[0])] += 1
                        continue
                    note(row)
                    remember(row, split)
                    write_line(streams[split], row)
                    if split == "candidate_train" and "preference" in row:
                        write_line(streams["preferences"], {"sample_id": row["sample_id"], "source": row["source"],
                                   "group_keys": row["group_keys"], **row["preference"]})
                    key = (row["operation"], row["function_id"], row["source"]["dataset_id"])
                    bucket = samples[key]
                    entry = (-rank("review:" + row["sample_id"]), row["sample_id"], row)
                    if len(bucket) < 3:
                        heapq.heappush(bucket, entry)
                    elif entry[0] > bucket[0][0]:
                        heapq.heapreplace(bucket, entry)
        print("CURATE final_test", flush=True)
        with (PARENT / "final_test/requests.jsonl").open(encoding="utf-8") as requests, \
             (PARENT / "final_test/references.jsonl").open(encoding="utf-8") as references:
            for a, b in zip(requests, references, strict=True):
                req, ref = json.loads(a), json.loads(b)
                if req["sample_id"] != ref["sample_id"]:
                    raise ValueError("Test request/reference mismatch")
                if not keep(ref["source"]):
                    excluded[("final_test", ref["source"]["source_file"].split("/")[0])] += 1
                    continue
                note(ref)
                remember({**ref, **req}, "final_test")
                write_line(streams["requests"], req)
                write_line(streams["references"], ref)
        for stream in streams.values():
            stream.close()
        review = [item[2] for key in sorted(samples) for item in sorted(samples[key], key=lambda x: -x[0])]
        with (stage / "review/samples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in review:
                write_line(stream, {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
                                    "source": row["source"], "input": row["input"], "reference": row["reference"],
                                    "review_status": "not_reviewed", "reviewer": None, "notes": None})
        flat = {"by_split_operation": {}, "by_split_function": {}, "by_split_language": {}, "by_split_source": {}}
        for (split, op, function, language, source), n in counts.items():
            for name, key in (("by_split_operation", f"{split}/{op}"), ("by_split_function", f"{split}/{function}"),
                              ("by_split_language", f"{split}/{language}"), ("by_split_source", f"{split}/{source}")):
                flat[name][key] = flat[name].get(key, 0) + n
        flat.update(rejected_or_reserved={"/".join(k): v for k, v in sorted(excluded.items())},
                    halueval_source_filter=dict(source_filter), review_sample_count=len(review), known_group_cross_split_count=0)
        base.write_json(stage / "review/counts.json", flat)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): base.file_hash(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"dataset_id": "functional_atoms", "version": "v0.9.1", "status": "frozen_project_partition_references_unreviewed",
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": SEED,
                    "parent_dataset": "functional_atoms/v0.9", "parent_manifest_sha256": base.file_hash(PARENT / "manifest.json"),
                    "generator_sha256": base.file_hash(Path(__file__)), "curation_policy_sha256": base.file_hash(POLICY),
                    "dependency_sha256": {"scripts/build_functional_atoms_review_v0_3.py": base.file_hash(Path(base.__file__))},
                    "parent_manifest": parent, "rechecked_source": metadata, "selection": policy,
                    "counts": flat, "artifacts_sha256": artifacts,
                    "limits": parent["limits"] + [
                        "All HaluEval dialogue pairs and QA pairs failing literal screening were excluded; one additional QA pair was excluded after assistant inspection.",
                        "A source right answer appearing in material does not guarantee that it answers the question; a source hallucinated answer not appearing literally does not prove it is false.",
                        "No explanation or supporting span is inferred for response candidates; all source pair labels remain unreviewed.",
                        "Use v0.9.1 train/validation/test together; older versions contain quarantined response pairs and source groups."]}
        base.write_json(stage / "manifest.json", manifest)
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("OUTPUT", OUTPUT, "COUNTS", json.dumps(flat, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
