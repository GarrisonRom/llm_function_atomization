#!/usr/bin/env python3
"""Audit development inputs against recorded training and gradient inputs.

This is a character-similarity clue scan, not a semantic leakage decision.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
DEV = BASE / "data_manifest/task_development.jsonl"
EXPERT = BASE / "data_manifest/expert_train.jsonl"
GRAD = BASE / "gradient_capture/plan/private_selection.jsonl"
SELECTION = BASE / "task_development_generation/selection.json"
PLAN = BASE / "sft/training_plan.json"
OUT = ROOT / "outputs/data_audits/paper_dev_cross_input_overlap_20261124_v1"
MIN_CHARS = 50
NUM, DEN = 17, 20
EXCLUDE_KEYS = {"role", "source_label", "domain", "item_id", "material_id", "id"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def leaf_texts(value, path="input", key=None):
    if isinstance(value, str):
        if key not in EXCLUDE_KEYS and value.strip():
            yield path, value
    elif isinstance(value, dict):
        for name, child in value.items():
            escaped = str(name).replace("~", "~0").replace("/", "~1")
            yield from leaf_texts(child, path + "/" + escaped, str(name))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from leaf_texts(child, path + "/" + str(index), key)


def grams(text):
    return {text[i:i + 5] for i in range(len(text) - 4)}


def prefix(value, frequency):
    ordered = sorted(value, key=lambda item: (frequency.get(item, 0), item))
    size = len(ordered) - (NUM * len(ordered) + DEN - 1) // DEN + 1
    return ordered[:size]


def add_leaf(store, text, location, counts, pool):
    text = canonical(text)
    if len(text) < MIN_CHARS:
        counts[pool + "/excluded_short_leaf_occurrences"] += 1
        return
    key = text_hash(text)
    if key not in store:
        store[key] = {"text": text, "locations": []}
    elif store[key]["text"] != text:
        raise ValueError("normalized text hash collision")
    store[key]["locations"].append(location)
    counts[pool + "/eligible_leaf_occurrences"] += 1


def location(row, source, line, field, pool):
    return {"pool": pool, "file": str(source.relative_to(ROOT)).replace("\\", "/"),
            "line_1based": line, "field": field, "sample_id": row.get("sample_id"),
            "material_group_id": row.get("material_group_id"),
            "operation": row.get("operation"), "source_dataset": row.get("source_dataset")}


def main():
    paths = [DEV, EXPERT, GRAD, SELECTION, PLAN]
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError("disk reserve below 35 GiB")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if selection.get("data_sha256") != before[str(DEV.relative_to(ROOT)).replace("\\", "/")]:
        raise ValueError("development selection data digest mismatch")
    selection_rows = selection["rows"]
    dev_ids = {r["sample_id"] for r in selection_rows}
    if len(dev_ids) != len(selection_rows) or len(dev_ids) != selection["sample_count"]:
        raise ValueError("duplicate or inconsistent selected development IDs")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    selected_ids = {r["sample_id"] for rows in plan["phases"].values() for r in rows}
    if len(selected_ids) != sum(len(rows) for rows in plan["phases"].values()):
        raise ValueError("duplicate selected SFT IDs")

    dev, protected, counts = {}, {}, Counter()
    found_dev, found_train, pool_groups = set(), set(), defaultdict(set)
    for source in (DEV, EXPERT, GRAD):
        with source.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                row = json.loads(line)
                sid = row["sample_id"]
                if source == DEV:
                    if sid not in dev_ids:
                        continue
                    if sid in found_dev:
                        raise ValueError("duplicate selected development ID")
                    found_dev.add(sid)
                    pool, store = "development_selected", dev
                elif source == EXPERT:
                    if sid in selected_ids:
                        found_train.add(sid)
                        pool = "sft_selected"
                    else:
                        pool = "expert_candidate_unselected"
                    store = protected
                else:
                    pool = str(row.get("partition") or "gradient_partition_missing")
                    store = protected
                counts[pool + "/rows"] += 1
                pool_groups[pool].add(row.get("material_group_id"))
                for field, text in leaf_texts(row.get("input")):
                    add_leaf(store, text, location(row, source, line_no, field, pool), counts, pool)
    if found_dev != dev_ids or found_train != selected_ids:
        raise ValueError("selected rows missing from source data")

    indexed = []
    for key, item in sorted(dev.items()):
        item["hash"] = key
        item["grams"] = grams(item["text"])
        indexed.append(item)
    frequency = Counter(g for item in indexed for g in item["grams"])
    index = defaultdict(list)
    for idx, item in enumerate(indexed):
        for gram in prefix(item["grams"], frequency):
            index[gram].append(idx)

    OUT.mkdir(parents=True, exist_ok=False)
    hitpath = OUT / "clues.jsonl.gz"
    answer_hits, group_hits, answer_hits_non_template = defaultdict(set), defaultdict(set), defaultdict(set)
    with gzip.open(hitpath, "wt", encoding="utf-8", newline="\n") as output:
        for other_key, item in sorted(protected.items()):
            other_grams = grams(item["text"])
            indices = set()
            for gram in prefix(other_grams, frequency):
                indices.update(index.get(gram, ()))
            counts["prefix_candidate_unique_text_pairs"] += len(indices)
            for idx in sorted(indices):
                candidate = indexed[idx]
                left = candidate["grams"]
                if DEN * min(len(left), len(other_grams)) < NUM * max(len(left), len(other_grams)):
                    continue
                counts["length_eligible_unique_text_pairs"] += 1
                intersection = len(left & other_grams)
                union = len(left) + len(other_grams) - intersection
                if not union or DEN * intersection < NUM * union:
                    continue
                dev_locs, other_locs = candidate["locations"], item["locations"]
                dev_answer_count = len({x["sample_id"] for x in dev_locs})
                dev_high_frequency = dev_answer_count >= 10
                pools = sorted({x["pool"] for x in other_locs})
                record = {"development_text_sha256": candidate["hash"], "protected_text_sha256": other_key,
                    "development_locations": dev_locs, "protected_locations": other_locs,
                    "intersection_5gram_count": intersection, "union_5gram_count": union,
                    "jaccard": intersection / union, "exact_normalized_text": candidate["hash"] == other_key,
                    "development_distinct_answer_count": dev_answer_count,
                    "high_frequency_in_development_ge_10_answers": dev_high_frequency,
                    "status": "similarity_clue_requires_context_review"}
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts["qualifying_unique_text_pairs"] += 1
                for pool in pools:
                    counts["qualifying_pairs/" + pool] += 1
                    for x in dev_locs:
                        answer_hits[pool].add(x["sample_id"])
                        group_hits[pool].add(x["material_group_id"])
                        if not dev_high_frequency:
                            answer_hits_non_template[pool].add(x["sample_id"])

    after = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}
    if before != after:
        raise RuntimeError("input changed during scan; outputs invalid")
    report = {"status": "complete_similarity_clues_not_semantic_leakage_verdict",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": {"normalization": "NFKC plus whitespace collapse, case preserved",
                   "min_leaf_chars": MIN_CHARS, "excluded_leaf_keys": sorted(EXCLUDE_KEYS),
                   "features": "unique consecutive Unicode character 5-grams",
                   "threshold": "exact Jaccard >= 17/20", "template_flag": "development text occurs in >=10 selected answers"},
        "development_selected_answers": len(found_dev), "sft_selected_answers": len(found_train),
        "unique_development_texts_compared": len(dev), "unique_protected_texts_compared": len(protected),
        "counts": dict(counts), "pool_distinct_material_groups": {k: len(v) for k, v in pool_groups.items()},
        "flagged_development_answers_by_protected_pool": {k: len(v) for k, v in answer_hits.items()},
        "flagged_development_groups_by_protected_pool": {k: len(v) for k, v in group_hits.items()},
        "flagged_development_answers_excluding_high_frequency_text_by_pool": {k: len(v) for k, v in answer_hits_non_template.items()},
        "inputs_sha256": before, "script_sha256": digest(Path(__file__)), "clues_sha256": digest(hitpath),
        "limitations": ["Only chosen development cases compared with inputs in two named protected manifests.",
            "No target-versus-input or target-versus-target comparisons; leaves shorter than 50 characters omitted.",
            "High-frequency text flag is heuristic and is reported separately, not proof of boilerplate.",
            "Character similarity neither proves identical task nor exhausts paraphrase, translation or embedded passage overlap.",
            "Locations and source records may overlap between pools; do not add their counts.",
            "All hits require contextual review; no records have been deleted or automatically classified as leakage."]}
    (OUT / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
