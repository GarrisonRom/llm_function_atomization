#!/usr/bin/env python3
"""Extend v0.7.2 with source-evidence relation candidates from VitaminC."""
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
import build_functional_atoms_v0_7 as prev

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data/functional_atoms_v0_8.json"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.8"
SEED = "functional-atoms-vitamin-c-2026-11-15"
LABELS = {"SUPPORTS": "supported", "REFUTES": "refuted", "NOT ENOUGH INFO": "not_enough_information"}


def rank(value):
    return int(hashlib.sha256((SEED + value).encode("utf-8")).hexdigest(), 16)


def source_rows(part, metadata, invalid):
    source = "vitaminc_train_subset" if part == "train" else "vitaminc_eval_subset"
    rel = part + ".jsonl"
    candidate_split = {"train": "candidate_train", "dev": "candidate_validation", "test": "test"}[part]
    for line_no, obj in base.read_jsonl(ROOT / "data/raw" / source / rel):
        claim, evidence, page, case = (obj.get(k) for k in ("claim", "evidence", "page", "case_id"))
        label, uid = obj.get("label"), obj.get("unique_id")
        if not base.fields_ok(claim, evidence, page, case, uid) or label not in LABELS:
            invalid[part + "_invalid"] += 1
            continue
        groups = ["vitaminc_case:" + base.stable_hash(case), "vitaminc_page:" + base.stable_hash(base.normalized(page)),
                  "vitaminc_claim:" + base.stable_hash(base.normalized(claim)),
                  "vitaminc_evidence:" + base.stable_hash(base.normalized(evidence))]
        row = base.make_record(metadata[source], rel, line_no - 1, uid, part, candidate_split,
                               "judge", "claim_evidence_relation", "wikipedia", "en",
                               {"instruction": "Using only the evidence, decide whether it supports or refutes the claim, or whether the evidence is insufficient.",
                                "claim": claim, "evidence": evidence},
                               {"label": LABELS[label], "source_label": label, "evidence_span_status": "not_annotated"}, groups,
                               {"method": "source_label_accuracy", "status": "not_implemented"},
                               ["Source evidence text and relation label are unreviewed; an insufficient-evidence label does not imply the claim is false.",
                                "Some evidence revisions are synthetic; source revision type is retained."])
        row["schema_version"] = "functional_atoms_v0.8"
        row["source"].update({"case_id": case, "wikipedia_page": page,
                              "wiki_revision_id": str(obj.get("wiki_revision_id", "")),
                              "revision_type": obj.get("revision_type"), "fever_id": obj.get("FEVER_id")})
        yield row


def texts(row):
    yield from prev.content_texts(row)
    evidence = row.get("input", {}).get("evidence")
    if isinstance(evidence, str) and len(evidence) >= 20:
        yield evidence


def add_index(row, exact, shingles):
    for value in texts(row):
        norm = base.normalized(value)
        if len(norm) >= 20:
            exact.add(base.stable_hash(norm))
            shingles.update(prev.all_shingles(value))


def overlaps(row, exact, shingles):
    return any(base.stable_hash(base.normalized(value)) in exact or any(x in shingles for x in prev.anchors(value))
               for value in texts(row))


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config["version"] != "v0.8" or config["seed"] != SEED:
        raise ValueError("Unexpected configuration")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    parent_dir = ROOT / config["parent"]
    parent = json.loads((parent_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in parent["artifacts_sha256"].items():
        if base.file_hash(parent_dir / name) != expected:
            raise ValueError(f"Parent artifact checksum mismatch: {name}")
    metadata = {
        "vitaminc_train_subset": base.load_source(ROOT, "vitaminc_train_subset", ["train.jsonl"]),
        "vitaminc_eval_subset": base.load_source(ROOT, "vitaminc_eval_subset", ["dev.jsonl", "test.jsonl"])}
    bad = collections.Counter()
    print("INDEX_VITAMINC_GROUPS", flush=True)
    group_parts = collections.defaultdict(set)
    vit_test_exact, vit_test_shingles = set(), set()
    vit_dev_exact, vit_dev_shingles = set(), set()
    for part in ("train", "dev", "test"):
        for row in source_rows(part, metadata, bad):
            for group in row["group_keys"]:
                group_parts[group].add(part)
            if part == "test":
                add_index(row, vit_test_exact, vit_test_shingles)
            elif part == "dev":
                add_index(row, vit_dev_exact, vit_dev_shingles)
    print("VITAMINC_GROUPS", len(group_parts), flush=True)

    inherited_test_exact, inherited_test_shingles = set(), set()
    inherited_val_exact, inherited_val_shingles = set(), set()
    with (parent_dir / "final_test/requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            add_index(json.loads(line), inherited_test_exact, inherited_test_shingles)
    with (parent_dir / "master/candidate_validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            add_index(json.loads(line), inherited_val_exact, inherited_val_shingles)
    print("INDEX_PARENT_COMPONENTS_AND_OVERLAPS", flush=True)
    components = prev.Components()
    blocked_keys = []
    for split in ("candidate_train", "candidate_validation"):
        with (parent_dir / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                components.add(row["group_keys"])
                if overlaps(row, vit_test_exact, vit_test_shingles) or (split == "candidate_train" and overlaps(row, vit_dev_exact, vit_dev_shingles)):
                    blocked_keys.append(row["group_keys"][0])
    blocked = {components.find(k) for k in blocked_keys}
    print("PARENT_BLOCKED_COMPONENTS", len(blocked), flush=True)

    # Block whole case/page/claim/evidence groups when any new training row
    # overlaps inherited validation/test. This is conservative across pages.
    vit_bad_groups = set()
    ignored = collections.Counter()
    for row in source_rows("train", metadata, ignored):
        if overlaps(row, inherited_test_exact, inherited_test_shingles) or overlaps(row, inherited_val_exact, inherited_val_shingles):
            vit_bad_groups.update(row["group_keys"])
    print("VIT_TRAIN_OVERLAP_KEYS", len(vit_bad_groups), flush=True)

    selected = collections.defaultdict(list)
    cap = config["new_source"]["test_max_per_label"]
    for row in source_rows("test", metadata, ignored):
        if any(len(group_parts[g]) > 1 for g in row["group_keys"]) or overlaps(row, inherited_test_exact, inherited_test_shingles):
            bad["vit_test_cross_split_or_existing_test_overlap"] += 1
            continue
        bucket = selected[row["reference"]["label"]]
        entry = (-rank(row["sample_id"]), row["sample_id"], row)
        if len(bucket) < cap:
            heapq.heappush(bucket, entry)
        elif entry[0] > bucket[0][0]:
            heapq.heapreplace(bucket, entry)
    vit_test_selected = [entry[2] for label in sorted(selected) for entry in sorted(selected[label], key=lambda x: -x[0])]
    if set(selected) != set(LABELS.values()) or any(len(x) < cap for x in selected.values()):
        raise ValueError("Insufficient held-out examples for a balanced VitaminC test")

    stage = Path(tempfile.mkdtemp(prefix=".v0.8-staging-", dir=OUTPUT.parent))
    seen_ids, group_split, counts = set(), {}, collections.Counter()
    review = collections.defaultdict(list)
    try:
        for folder in ("master", "final_test", "views", "review"):
            (stage / folder).mkdir()
        streams = {name: (stage / rel).open("w", encoding="utf-8", newline="\n") for name, rel in {
            "candidate_train": "master/candidate_train.jsonl", "candidate_validation": "master/candidate_validation.jsonl",
            "requests": "final_test/requests.jsonl", "references": "final_test/references.jsonl",
            "preferences": "views/candidate_train_preference_preview.jsonl"}.items()}

        def remember(row, split):
            sid = row["sample_id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample ID: {sid}")
            seen_ids.add(sid)
            for group in row["group_keys"]:
                old = group_split.setdefault(group, split)
                if old != split:
                    raise ValueError(f"Known group crossed splits: {group}")
            counts[(split, row["operation"], row["function_id"], row["language"], row["source"]["dataset_id"])] += 1

        def train_write(row):
            split = row["candidate_split"]
            remember(row, split)
            write_jsonl(streams[split], row)
            if split == "candidate_train" and "preference" in row:
                write_jsonl(streams["preferences"], {"sample_id": row["sample_id"], "source": row["source"],
                            "group_keys": row["group_keys"], **row["preference"]})
            key = (row["operation"], row["function_id"], row["source"]["dataset_id"])
            bucket = review[key]
            entry = (-rank("review:" + row["sample_id"]), row["sample_id"], row)
            if len(bucket) < 3:
                heapq.heappush(bucket, entry)
            elif entry[0] > bucket[0][0]:
                heapq.heapreplace(bucket, entry)

        print("WRITE_TEST", flush=True)
        with (parent_dir / "final_test/requests.jsonl").open(encoding="utf-8") as a, \
             (parent_dir / "final_test/references.jsonl").open(encoding="utf-8") as b:
            for a_line, b_line in zip(a, b, strict=True):
                request, reference = json.loads(a_line), json.loads(b_line)
                if request["sample_id"] != reference["sample_id"]:
                    raise ValueError("Parent test request/reference mismatch")
                row = {**reference, **request}
                remember(row, "final_test")
                streams["requests"].write(a_line)
                streams["references"].write(b_line)
        for row in vit_test_selected:
            remember(row, "final_test")
            write_jsonl(streams["requests"], prev.test_request(row))
            write_jsonl(streams["references"], prev.test_reference(row))

        print("WRITE_PARENT", flush=True)
        for split in ("candidate_train", "candidate_validation"):
            with (parent_dir / "master" / (split + ".jsonl")).open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if components.find(row["group_keys"][0]) in blocked:
                        bad["parent_group_quarantined_for_new_heldout"] += 1
                        continue
                    train_write(row)
        print("WRITE_VITAMINC_TRAIN_VALIDATION", flush=True)
        for part in ("train", "dev"):
            for row in source_rows(part, metadata, ignored):
                if any(len(group_parts[g]) > 1 for g in row["group_keys"]):
                    bad["vit_" + part + "_source_split_group_quarantine"] += 1
                elif part == "train" and any(g in vit_bad_groups for g in row["group_keys"]):
                    bad["vit_train_existing_holdout_group_quarantine"] += 1
                elif part == "dev" and overlaps(row, inherited_test_exact, inherited_test_shingles):
                    bad["vit_dev_existing_test_overlap"] += 1
                else:
                    train_write(row)
        for stream in streams.values():
            stream.close()
        samples = [x[2] for k in sorted(review) for x in sorted(review[k], key=lambda y: -y[0])]
        with (stage / "review/samples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in samples:
                write_jsonl(stream, {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
                                     "source": row["source"], "input": row["input"], "reference": row["reference"],
                                     "review_status": "not_reviewed", "reviewer": None, "notes": None})
        flat = {"by_split_operation": {}, "by_split_function": {}, "by_split_language": {}, "by_split_source": {}}
        for (split, operation, function, language, source), n in counts.items():
            for field, key in (("by_split_operation", f"{split}/{operation}"), ("by_split_function", f"{split}/{function}"),
                               ("by_split_language", f"{split}/{language}"), ("by_split_source", f"{split}/{source}")):
                flat[field][key] = flat[field].get(key, 0) + n
        flat.update(rejected_or_reserved=dict(sorted(bad.items())), review_sample_count=len(samples),
                    known_group_cross_split_count=0, vitamin_c_test_selected=len(vit_test_selected))
        base.write_json(stage / "review/counts.json", flat)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): base.file_hash(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"dataset_id": "functional_atoms", "version": "v0.8", "status": "frozen_project_partition_references_unreviewed",
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": SEED,
                    "parent_dataset": config["parent"], "parent_manifest_sha256": base.file_hash(parent_dir / "manifest.json"),
                    "generator_sha256": base.file_hash(Path(__file__)), "config_sha256": base.file_hash(CONFIG),
                    "dependency_sha256": {"scripts/build_functional_atoms_review_v0_3.py": base.file_hash(Path(base.__file__)),
                                          "scripts/build_functional_atoms_v0_7.py": base.file_hash(Path(prev.__file__))},
                    "parent_manifest": parent, "added_sources": metadata, "selection": config,
                    "counts": flat, "artifacts_sha256": artifacts,
                    "limits": parent["limits"] + [
                        "VitaminC source labels and evidence are unreviewed and some revisions are synthetic; evidence spans and explanations are not invented.",
                        "VitaminC train/dev/test groups are quarantined if case, page, exact claim or exact evidence cross source splits.",
                        "Cross-source overlap checks are exact text plus sampled 13-word anchors; paraphrases, translations and pretraining contamination remain unmeasured.",
                        "Do not mix v0.8 with v0.7.2 train/validation, v0.6 or unclassified Aya: groups were newly quarantined for held-out data."]}
        base.write_json(stage / "manifest.json", manifest)
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("OUTPUT", OUTPUT, "COUNTS", json.dumps(flat, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
