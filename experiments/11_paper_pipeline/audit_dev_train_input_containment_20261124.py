#!/usr/bin/env python3
"""Find exact normalized input-field containment, not semantic leakage verdicts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from audit_dev_train_text_overlap_20261124 import (
    ROOT, DEV, EXPERT, GRAD, SELECTION, PLAN, MIN_CHARS,
    canonical, digest, grams, leaf_texts, location,
)

OUT = ROOT / "outputs/data_audits/paper_dev_cross_input_containment_20261124_v1"


def add(store, text, loc, counts, pool):
    text = canonical(text)
    if len(text) < MIN_CHARS:
        counts[pool + "/excluded_short_leaf_occurrences"] += 1
        return
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if key in store and store[key]["text"] != text:
        raise ValueError("normalized text hash collision")
    store.setdefault(key, {"text": text, "locations": []})["locations"].append(loc)
    counts[pool + "/eligible_leaf_occurrences"] += 1


def main():
    paths = (DEV, EXPERT, GRAD, SELECTION, PLAN)
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError("disk reserve below 35 GiB")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if selection["data_sha256"] != before[str(DEV.relative_to(ROOT)).replace("\\", "/")]:
        raise ValueError("development selection data digest mismatch")
    dev_ids = {r["sample_id"] for r in selection["rows"]}
    if len(dev_ids) != len(selection["rows"]) or len(dev_ids) != selection["sample_count"]:
        raise ValueError("duplicate development IDs")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    train_ids = {r["sample_id"] for rows in plan["phases"].values() for r in rows}
    if len(train_ids) != sum(len(rows) for rows in plan["phases"].values()):
        raise ValueError("duplicate SFT IDs")
    dev, protected, counts = {}, {}, Counter()
    found_dev, found_train = set(), set()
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
                    pool = "sft_selected" if sid in train_ids else "expert_candidate_unselected"
                    if sid in train_ids:
                        found_train.add(sid)
                    store = protected
                else:
                    pool, store = str(row.get("partition") or "gradient_partition_missing"), protected
                counts[pool + "/rows"] += 1
                for field, value in leaf_texts(row.get("input")):
                    add(store, value, location(row, source, line_no, field, pool), counts, pool)
    if found_dev != dev_ids or found_train != train_ids:
        raise ValueError("selected rows missing from source data")

    indexed = [{"hash": key, **item, "grams": grams(item["text"])} for key, item in sorted(dev.items())]
    frequency = Counter(g for item in indexed for g in item["grams"])
    all_index, anchor_index = defaultdict(list), defaultdict(list)
    for idx, item in enumerate(indexed):
        for g in item["grams"]:
            all_index[g].append(idx)
        anchor = min(item["grams"], key=lambda g: (frequency[g], g))
        anchor_index[anchor].append(idx)

    OUT.mkdir(parents=True, exist_ok=False)
    clue_file = OUT / "clues.jsonl.gz"
    answers, groups, non_template_answers = defaultdict(set), defaultdict(set), defaultdict(set)
    with gzip.open(clue_file, "wt", encoding="utf-8", newline="\n") as output:
        for position, (key, other) in enumerate(sorted(protected.items()), 1):
            other_grams = grams(other["text"])
            candidates = set()
            for gram in other_grams:
                candidates.update(anchor_index.get(gram, ()))
            forward_count = len(candidates)
            # If any gram is absent from all dev strings, other cannot be a substring of a dev string.
            rare = min(other_grams, key=lambda g: (frequency.get(g, 0), g))
            if frequency.get(rare, 0):
                candidates.update(all_index[rare])
            counts["forward_candidates"] += forward_count
            counts["combined_candidates"] += len(candidates)
            for idx in sorted(candidates):
                left = indexed[idx]
                left_in_right = left["text"] in other["text"]
                right_in_left = other["text"] in left["text"]
                if not left_in_right and not right_in_left:
                    continue
                relation = "equal" if left_in_right and right_in_left else (
                    "development_inside_protected" if left_in_right else "protected_inside_development")
                dev_locs, protected_locs = left["locations"], other["locations"]
                dev_count = len({x["sample_id"] for x in dev_locs})
                high_frequency = dev_count >= 10
                pools = {x["pool"] for x in protected_locs}
                output.write(json.dumps({"development_text_sha256": left["hash"],
                    "protected_text_sha256": key, "development_locations": dev_locs,
                    "protected_locations": protected_locs, "relation": relation,
                    "development_characters": len(left["text"]), "protected_characters": len(other["text"]),
                    "development_distinct_answer_count": dev_count,
                    "high_frequency_in_development_ge_10_answers": high_frequency,
                    "status": "exact_containment_clue_requires_context_review"},
                    ensure_ascii=False, separators=(",", ":")) + "\n")
                counts["qualifying_unique_text_pairs"] += 1
                counts["relation/" + relation] += 1
                for pool in pools:
                    counts["qualifying_pairs/" + pool] += 1
                    for loc in dev_locs:
                        answers[pool].add(loc["sample_id"])
                        groups[pool].add(loc["material_group_id"])
                        if not high_frequency:
                            non_template_answers[pool].add(loc["sample_id"])
            if position % 5000 == 0:
                print(json.dumps({"protected_unique_texts_scanned": position,
                                  "qualifying_unique_text_pairs": counts["qualifying_unique_text_pairs"]}), flush=True)
    after = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}
    if before != after:
        raise RuntimeError("input changed during scan")
    report = {"status": "complete_exact_containment_clues_not_semantic_leakage_verdict",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": {"normalization": "NFKC plus whitespace collapse, case preserved",
                   "min_leaf_chars": MIN_CHARS, "comparison": "exact substring in either direction",
                   "candidate_index": "one rare development 5-gram anchor plus rare protected 5-gram reverse index",
                   "high_frequency_flag": "development text occurs in >=10 selected answers"},
        "development_selected_answers": len(found_dev), "sft_selected_answers": len(found_train),
        "unique_development_texts_compared": len(dev), "unique_protected_texts_compared": len(protected),
        "counts": dict(counts), "flagged_development_answers_by_protected_pool": {k: len(v) for k, v in answers.items()},
        "flagged_development_groups_by_protected_pool": {k: len(v) for k, v in groups.items()},
        "flagged_development_answers_excluding_high_frequency_text_by_pool": {k: len(v) for k, v in non_template_answers.items()},
        "inputs_sha256": before, "script_sha256": digest(Path(__file__)), "clues_sha256": digest(clue_file),
        "limitations": ["Compares only input leaves >=50 characters in the selected manifests.",
            "Exact containment misses changes in wording, punctuation, order and partial passages.",
            "High-frequency flag is a heuristic, not a semantic boilerplate decision.",
            "Same text can be normal evidence, an instruction template or actual material overlap.",
            "Cross-pool locations may overlap; counts are not additive; all clues require contextual review.",
            "No answer leakage or comprehensive isolation claim follows; no data are deleted."]}
    (OUT / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
