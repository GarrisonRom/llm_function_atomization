#!/usr/bin/env python3
"""Audit v0.7 artifacts, known groups and deterministic task contracts.

This is a dataset audit, not a semantic quality, rights or pretraining-leakage
certification. Official test solutions stay in the separate reference file.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/functional_atoms/v0.7"
OUTPUT = ROOT / "outputs/data_audits/functional_atoms_v0_7"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {OUTPUT}")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["artifacts_sha256"].items():
        if sha256(DATA / name) != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    print("CHECKSUMS_OK", len(manifest["artifacts_sha256"]), flush=True)

    counts, issues = collections.Counter(), collections.Counter()
    labels, origins = collections.Counter(), collections.Counter()
    examples = collections.defaultdict(list)
    ids, group_splits = set(), {}
    parallel = collections.defaultdict(lambda: collections.defaultdict(set))

    def issue(kind, sid):
        issues[kind] += 1
        if len(examples[kind]) < 5:
            examples[kind].append(sid)

    def inspect(row, split):
        sid = row["sample_id"]
        if sid in ids:
            issue("duplicate_sample_id", sid)
        ids.add(sid)
        source = row["source"]["dataset_id"]
        operation, function = row["operation"], row["function_id"]
        inp, ref, quality = row["input"], row["reference"], row["quality"]
        for key in (("split_operation", split, operation), ("split_function", split, function),
                    ("split_language", split, row["language"]), ("split_source", split, source)):
            counts[key] += 1
        origins[(split, function, quality.get("reference_origin", "unknown"))] += 1
        if ref.get("label") is not None:
            labels[(split, function, str(ref["label"]))] += 1
        if quality.get("review_status") != "not_reviewed":
            issue("unexpected_review_status", sid)
        if not row.get("group_keys"):
            issue("missing_group_keys", sid)
        for group in row.get("group_keys", []):
            old = group_splits.setdefault(group, split)
            if old != split:
                issue("known_group_cross_split", sid)
        if operation == "choose":
            options = inp.get("candidates", [])
            option_ids = [x.get("id") for x in options]
            if len(option_ids) < 2 or len(set(option_ids)) != len(option_ids) or ref.get("answer_id") not in option_ids:
                issue("invalid_choice_mapping", sid)
        if function == "answer_from_given_passage" and ref.get("output_text") not in inp["passage"]:
            issue("answer_not_in_passage", sid)
        if function == "evidence_relation_with_evidence":
            sentence_ids = {x["id"] for x in inp["sentences"]}
            if not ref.get("evidence_sets") or any(not set(s).issubset(sentence_ids) for s in ref["evidence_sets"]):
                issue("invalid_evidence_sentence_ids", sid)
        if function == "claim_evidence_relation":
            expected = {"SUPPORTS": "supported", "REFUTES": "refuted", "NOT ENOUGH INFO": "not_enough_information"}
            if (not inp.get("claim") or not inp.get("evidence") or
                    expected.get(ref.get("source_label")) != ref.get("label") or
                    ref.get("evidence_span_status") != "not_annotated"):
                issue("claim_evidence_mapping_mismatch", sid)
        if function == "response_hallucination_given_material":
            expected = {"source_right": "non_hallucinated", "source_hallucinated": "hallucinated"}
            if (not inp.get("material") or not inp.get("response") or
                    expected.get(ref.get("source_label")) != ref.get("label") or
                    ref.get("evidence_span_status") != "not_annotated"):
                issue("response_designation_mapping_mismatch", sid)
            if source == "halueval_mirror" and row["source"]["source_file"].startswith("qa/"):
                found = normalize(inp.get("response", "")) in normalize(inp.get("material", ""))
                if found != (ref.get("source_label") == "source_right"):
                    issue("halueval_qa_literal_screen_mismatch", sid)
        if function == "choose_response_given_material" and source == "halueval_mirror" and row["source"]["source_file"].startswith("qa/"):
            by_id = {x["id"]: x["text"] for x in inp["candidates"]}
            chosen = ref.get("answer_id")
            if (chosen not in by_id or normalize(by_id[chosen]) not in normalize(inp["material"]) or
                    any(normalize(text) in normalize(inp["material"]) for key, text in by_id.items() if key != chosen)):
                issue("halueval_qa_choice_literal_screen_mismatch", sid)
        if function == "exact_quote_in_passage":
            present = inp["quote"] in inp["passage"]
            if (ref.get("label") == "present") != present or ref.get("label") not in {"present", "absent"}:
                issue("quote_judge_label_mismatch", sid)
            for span in ref.get("evidence_spans", []):
                if inp["passage"][span["start_char"]:span["end_char"]] != inp["quote"]:
                    issue("quote_evidence_span_mismatch", sid)
        if function == "choose_exact_quote_in_passage":
            hits = [x["id"] for x in inp["candidates"] if x["text"] in inp["passage"]]
            if hits != [ref.get("answer_id")]:
                issue("quote_choice_mismatch", sid)
        if function == "counterfactual_exact_year_edit":
            original, old, new = inp["original_text"], inp["requested_old"], inp["requested_new"]
            if original.count(old) != 1 or ref["edited_text"] != original.replace(old, new, 1):
                issue("year_edit_rule_mismatch", sid)
        if function == "code_edit_from_commit_description" and inp["original_code"] == ref["edited_code"]:
            issue("code_edit_unchanged", sid)
        if "preference" in row:
            options = {x["id"]: x["text"] for x in inp["candidates"]}
            p = row["preference"]
            if p["chosen"] == p["rejected"] or options.get(ref["answer_id"]) != p["chosen"]:
                issue("preference_mapping_mismatch", sid)
        if source in {"mgsm_official", "belebele_zh_en"}:
            for group in row["group_keys"]:
                parallel[source][group].add(row["language"])

    for split in ("candidate_train", "candidate_validation"):
        with (DATA / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("candidate_split") != split:
                    issue("training_split_field_mismatch", row.get("sample_id", "unknown"))
                inspect(row, split)
        print("INSPECTED", split, flush=True)

    with (DATA / "final_test/requests.jsonl").open(encoding="utf-8") as requests, \
         (DATA / "final_test/references.jsonl").open(encoding="utf-8") as references:
        for request_line, reference_line in itertools.zip_longest(requests, references):
            if request_line is None or reference_line is None:
                issue("test_request_reference_count_mismatch", "end_of_file")
                break
            request, reference = json.loads(request_line), json.loads(reference_line)
            if request.get("sample_id") != reference.get("sample_id"):
                issue("test_request_reference_id_mismatch", request.get("sample_id", "unknown"))
            if any(key in request for key in ("reference", "quality", "evaluation", "source")):
                issue("test_request_has_reference_metadata", request.get("sample_id", "unknown"))
            inspect({**reference, **request}, "final_test")
    print("INSPECTED final_test", flush=True)
    expected_languages = {"mgsm_official": {"bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"},
                          "belebele_zh_en": {"en", "zh-Hans", "zh-Hant"}}
    for source, groups in parallel.items():
        for group, languages in groups.items():
            if languages != expected_languages[source]:
                issue("incomplete_parallel_language_group", source + ":" + group)
    for (kind, split, value), n in counts.items():
        expected_name = {"split_operation": "by_split_operation", "split_function": "by_split_function",
                         "split_language": "by_split_language", "split_source": "by_split_source"}[kind]
        if manifest["counts"][expected_name].get(f"{split}/{value}") != n:
            issue("manifest_count_mismatch", f"{split}/{value}")

    def flatten(counter):
        return {"/".join(key): value for key, value in sorted(counter.items())}
    report = {"status": "automated_checks_only_not_human_review",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "dataset_manifest_sha256": sha256(DATA / "manifest.json"), "count": len(ids),
              "counts": flatten(counts), "labels": flatten(labels), "reference_origins": flatten(origins),
              "parallel_group_counts": {name: len(groups) for name, groups in parallel.items()},
              "issues": dict(sorted(issues.items())), "issue_example_ids": dict(examples),
              "limits": ["Structural and rule checks cannot establish semantic correctness or licensing.",
                         "Known grouping does not cover every cross-source paraphrase or foundation-model pretraining exposure.",
                         "No code from any benchmark was executed; source test references remain unreviewed."]}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".v0.7-audit-", dir=OUTPUT.parent))
    (stage / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.rename(stage, OUTPUT)
    print("AUDIT_OUTPUT", OUTPUT, "RECORDS", len(ids), "ISSUES", dict(issues), flush=True)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
