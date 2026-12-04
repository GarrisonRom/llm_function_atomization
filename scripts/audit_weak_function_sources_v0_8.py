#!/usr/bin/env python3
"""Profile downloaded evidence/response sources before possible integration."""
from __future__ import annotations

import collections
import datetime
import json
import os
from pathlib import Path
import tempfile

import build_functional_atoms_review_v0_3 as base
import build_functional_atoms_v0_7 as common

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/data_audits/weak_sources_v0_8"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    files = {
        "ragtruth_de_translated": ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
        "absinth_german_faithfulness": [f"data/{x}-00000-of-00001.parquet" for x in ("train", "validation", "test")],
        "halueval_mirror": [f"{x}/data-00000-of-00001.parquet" for x in ("qa", "dialogue", "summarization")],
        "vitaminc_train_subset": ["train.jsonl"], "vitaminc_eval_subset": ["dev.jsonl", "test.jsonl"],
        "cnn_dailymail_1_0_subset_v0_7": ["1.0.0/test-00000-of-00001.parquet"]}
    metadata = {name: base.load_source(ROOT, name, paths) for name, paths in files.items()}
    print("CHECKSUMS_OK", flush=True)

    result = {}
    by_part, labels, invalid, no_span = {}, collections.Counter(), 0, collections.Counter()
    for part in ("train", "test"):
        p = ROOT / "data/raw/ragtruth_de_translated/data" / f"{part}-00000-of-00001.parquet"
        prompts, n = set(), 0
        for _, row in base.parquet_rows(p):
            n += 1
            prompts.add(base.stable_hash(base.normalized(row.get("prompt") or "")))
            spans = row.get("labels") or []
            if not spans:
                no_span[part] += 1
            for item in spans:
                labels[(part, str(item.get("label")))] += 1
                start, end = item.get("start"), item.get("end")
                if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(row.get("answer") or ""):
                    invalid += 1
        by_part[part] = {"records": n, "prompt_hashes": prompts}
    result["ragtruth_de_translated"] = {"records_by_split": {k: v["records"] for k, v in by_part.items()},
        "no_labeled_spans_by_split": dict(no_span), "span_labels": {"/".join(k): v for k, v in labels.items()},
        "invalid_span_offsets": invalid,
        "exact_prompt_hashes_cross_train_test": len(by_part["train"]["prompt_hashes"] & by_part["test"]["prompt_hashes"]),
        "limit": "Offset bounds do not prove translated spans or inherited semantic labels are correct."}

    by_part = {}
    for part in ("train", "validation", "test"):
        p = ROOT / "data/raw/absinth_german_faithfulness/data" / f"{part}-00000-of-00001.parquet"
        article_ids, labels, n = set(), collections.Counter(), 0
        for _, row in base.parquet_rows(p):
            n += 1
            article_ids.add(row["article_id"])
            labels[row["label"]] += 1
        by_part[part] = {"records": n, "article_ids": article_ids, "labels": dict(labels)}
    result["absinth_german_faithfulness"] = {
        "records_by_split": {k: v["records"] for k, v in by_part.items()},
        "labels_by_split": {k: v["labels"] for k, v in by_part.items()},
        "shared_article_ids_train_test": len(by_part["train"]["article_ids"] & by_part["test"]["article_ids"]),
        "shared_article_ids_validation_test": len(by_part["validation"]["article_ids"] & by_part["test"]["article_ids"]),
        "limit": "Original articles are absent, so evidence-conditioned labels cannot be audited from this dataset alone."}

    exact, shingles = set(), set()
    for _, row in base.parquet_rows(ROOT / "data/raw/cnn_dailymail_1_0_subset_v0_7/1.0.0/test-00000-of-00001.parquet"):
        article = row.get("article") or ""
        exact.add(base.stable_hash(base.normalized(article)))
        shingles.update(common.all_shingles(article))
    halueval = {}
    for part in ("qa", "dialogue", "summarization"):
        p = ROOT / "data/raw/halueval_mirror" / part / "data-00000-of-00001.parquet"
        n, equal, exact_matches, anchor_matches = 0, 0, 0, 0
        for _, row in base.parquet_rows(p):
            n += 1
            keys = {"qa": ("right_answer", "hallucinated_answer"), "dialogue": ("right_response", "hallucinated_response"),
                    "summarization": ("right_summary", "hallucinated_summary")}[part]
            if row.get(keys[0]) == row.get(keys[1]):
                equal += 1
            if part == "summarization":
                doc = row.get("document") or ""
                is_exact = base.stable_hash(base.normalized(doc)) in exact
                exact_matches += is_exact
                anchor_matches += not is_exact and any(x in shingles for x in common.anchors(doc))
        halueval[part] = {"source_pairs": n, "identical_designated_responses": equal}
        if part == "summarization":
            halueval[part].update(cnn_official_test_exact_article_matches=exact_matches,
                                   cnn_official_test_sampled_13word_anchor_matches_excluding_exact=anchor_matches)
    result["halueval_mirror"] = halueval

    groups, parts = {}, {}
    for part in ("train", "dev", "test"):
        source = "vitaminc_train_subset" if part == "train" else "vitaminc_eval_subset"
        p = ROOT / "data/raw" / source / f"{part}.jsonl"
        seen, labels, n = {k: set() for k in ("case_id", "page", "claim", "evidence")}, collections.Counter(), 0
        for _, row in base.read_jsonl(p):
            n += 1
            labels[row.get("label", "unknown")] += 1
            for key in seen:
                seen[key].add(base.stable_hash(base.normalized(str(row.get(key) or ""))))
        groups[part] = seen
        parts[part] = {"records": n, "labels": dict(labels)}
    overlaps = {}
    for key in ("case_id", "page", "claim", "evidence"):
        overlaps[key] = {a + "/" + b: len(groups[a][key] & groups[b][key])
                         for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    result["vitaminc"] = {"source_splits": parts, "distinct_normalized_values_shared_between_splits": overlaps,
                           "limit": "Labels and evidence are source-provided and unreviewed; no evidence-span annotations are inferred."}
    report = {"status": "automated_structural_checks_only", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "sources": metadata, "findings": result,
              "limits": ["No semantic, licensing, pretraining-contamination or exhaustive near-duplicate validation was performed.",
                         "Only VitaminC was integrated into functional_atoms/v0.8; other sources remain separately held candidates."]}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".weak-sources-v0.8-", dir=OUTPUT.parent))
    base.write_json(stage / "audit.json", report)
    os.rename(stage, OUTPUT)
    print("OUTPUT", OUTPUT, "FINDINGS", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
