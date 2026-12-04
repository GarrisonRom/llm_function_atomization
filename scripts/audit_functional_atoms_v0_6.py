#!/usr/bin/env python3
"""Inspect v0.6 candidate records and write a reproducible, unreviewed audit snapshot."""
from __future__ import annotations

import collections
import datetime
import hashlib
import heapq
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/functional_atoms_scale/v0.6"
OUTPUT = ROOT / "outputs/data_audits/functional_atoms_v0_6"
SEED = "functional-atoms-audit-2026-11-14"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile(values, p):
    if not values:
        return None
    values.sort()
    return values[round((len(values) - 1) * p)]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Audit snapshot already exists: {OUTPUT}")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    source = DATA / "master/tasks.jsonl"
    expected = manifest["artifacts_sha256"]["master/tasks.jsonl"]
    if sha256(source) != expected:
        raise ValueError("v0.6 input checksum mismatch")
    stats = collections.defaultdict(lambda: {"count": 0, "splits": collections.Counter(),
                                              "languages": collections.Counter(), "sources": collections.Counter(),
                                              "reference_origin": collections.Counter(), "labels": collections.Counter(),
                                              "input_json_lengths": [], "reference_json_lengths": [],
                                              "issues": collections.Counter()})
    samples = collections.defaultdict(list)
    known_groups = {}
    cross_split_groups = set()
    total = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            total += 1
            key = (row["operation"], row["function_id"])
            stat = stats[key]
            stat["count"] += 1
            stat["splits"][row["candidate_split"]] += 1
            stat["languages"][row["language"]] += 1
            stat["sources"][row["source"]["dataset_id"]] += 1
            stat["reference_origin"][row["quality"]["reference_origin"]] += 1
            stat["input_json_lengths"].append(len(json.dumps(row["input"], ensure_ascii=False)))
            stat["reference_json_lengths"].append(len(json.dumps(row["reference"], ensure_ascii=False)))
            if row["reference"].get("label"):
                stat["labels"][row["reference"]["label"]] += 1
            if row["quality"]["review_status"] != "not_reviewed":
                stat["issues"]["unexpected_review_status"] += 1
            for group in row["group_keys"]:
                prev = known_groups.setdefault(group, row["candidate_split"])
                if prev != row["candidate_split"]:
                    cross_split_groups.add(group)
            inp, ref = row["input"], row["reference"]
            if row["operation"] == "choose":
                ids = [x["id"] for x in inp["candidates"]]
                if ref["answer_id"] not in ids or len(ids) != len(set(ids)):
                    stat["issues"]["invalid_choice_reference"] += 1
            if row["function_id"] == "answer_from_given_passage":
                if ref.get("output_text") not in inp["passage"]:
                    stat["issues"]["reference_not_in_passage"] += 1
            if row["function_id"] == "evidence_relation_with_evidence":
                ids = {x["id"] for x in inp["sentences"]}
                if not ref.get("evidence_sets") or any(not set(s).issubset(ids) for s in ref["evidence_sets"]):
                    stat["issues"]["invalid_evidence_id"] += 1
            if row["function_id"] == "adversarial_nli_relation" and not ref.get("annotator_reason"):
                stat["issues"]["source_reason_absent"] += 1
            if row["function_id"] == "code_edit_from_commit_description":
                if inp["original_code"] == ref["edited_code"]:
                    stat["issues"]["code_unchanged"] += 1
            if row["function_id"] == "counterfactual_exact_year_edit":
                expected_text = inp["original_text"].replace(inp["requested_old"], inp["requested_new"], 1)
                if inp["original_text"].count(inp["requested_old"]) != 1 or ref["edited_text"] != expected_text:
                    stat["issues"]["invalid_rule_edit"] += 1
            if "preference" in row:
                a, b = row["preference"]["chosen"], row["preference"]["rejected"]
                if a == b or inp["candidates"][0 if ref["answer_id"] == "A" else 1]["text"] != a:
                    stat["issues"]["preference_mapping_mismatch"] += 1
            sample_key = (row["operation"], row["function_id"], row["source"]["dataset_id"], row["candidate_split"])
            # Keep three hash-sampled records per function/source/split, independent of file order.
            priority = int(hashlib.sha256((SEED + row["sample_id"]).encode()).hexdigest(), 16)
            item = (-priority, row["sample_id"], row)
            bucket = samples[sample_key]
            if len(bucket) < 3:
                heapq.heappush(bucket, item)
            elif priority < -bucket[0][0]:
                heapq.heapreplace(bucket, item)
    summary = {}
    for (operation, function), s in sorted(stats.items()):
        values = {}
        for field in ("input_json_lengths", "reference_json_lengths"):
            v = s.pop(field)
            values[field] = {"min": min(v), "p50": quantile(v, .5), "p90": quantile(v, .9), "max": max(v)}
        summary[f"{operation}/{function}"] = {k: dict(v) if isinstance(v, collections.Counter) else v for k, v in s.items()} | values
    report = {"status": "automated_checks_only_not_human_review", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "input_sha256": expected, "count": total, "known_cross_split_group_count": len(cross_split_groups),
              "length_unit": "Unicode code points in JSON-serialized input/reference, not tokens or material-only length",
              "functions": summary,
              "limits": ["Checks are structural and do not verify semantic correctness, permissions, source rights or near-duplicates.",
                         "Hash-sampled examples require human review; the report is not a quality approval."]}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".v0.6-audit-", dir=OUTPUT.parent))
    try:
        (stage / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (stage / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for k in sorted(samples):
                for _, _, row in sorted(samples[k], key=lambda x: -x[0]):
                    item = {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
                            "candidate_split": row["candidate_split"], "language": row["language"],
                            "source": row["source"], "input": row["input"], "reference": row["reference"],
                            "review_status": "not_reviewed", "reviewer": None, "review_notes": None}
                    f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.rename(stage, OUTPUT)
    except BaseException:
        print("AUDIT_STAGING_RETAINED", stage, flush=True)
        raise
    print("AUDIT_OUTPUT", OUTPUT, "RECORDS", total, "SAMPLES", sum(map(len, samples.values())),
          "CROSS_SPLIT_GROUPS", len(cross_split_groups), flush=True)


if __name__ == "__main__":
    main()
