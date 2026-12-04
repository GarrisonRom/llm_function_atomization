#!/usr/bin/env python3
"""Build a deterministic, provenance-preserving review subset of real task data.

This is a curation export, not a training-ready release. Source labels and
references remain unreviewed; simple rule-generated preferences are previews,
not human-reviewed labels. Parquet reading requires pyarrow (the project-local
.deps/pyarrow is automatically added if present).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import tarfile
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ARROW = ROOT / ".deps" / "pyarrow"
if LOCAL_ARROW.is_dir():
    sys.path.insert(0, str(LOCAL_ARROW))

VERSION = "3.0.0"
ACTIVE_SEED = "functional-atoms-review-2026-11-14"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_hash(value: str) -> str:
    return digest(value.encode("utf-8"))


def normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def grouped_split(group: str) -> str:
    return "candidate_validation" if int(stable_hash(ACTIVE_SEED + group)[:8], 16) % 10 == 0 else "candidate_train"


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                yield line_no, json.loads(line)


def archive_jsonl(archive: tarfile.TarFile, name: str):
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"Missing archive member: {name}")
    for line_no, line in enumerate(stream, 1):
        if line.strip():
            yield line_no, json.loads(line)


def parquet_rows(path: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required; install it or use .deps/pyarrow") from exc
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            yield index, row
            index += 1


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_source(root: Path, source_id: str, expected: list[str]) -> dict:
    source_dir = root / "data" / "raw" / source_id
    metadata = json.loads((source_dir / "SOURCE.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError(f"Source is not marked complete: {source_id}")
    entries = {entry.get("path", entry.get("name")): entry for entry in metadata["files"]}
    checksums = {}
    for relative in expected:
        entry = entries.get(relative)
        if not entry or not entry.get("sha256"):
            raise ValueError(f"No recorded source checksum: {source_id}/{relative}")
        actual = file_hash(source_dir / relative)
        if actual != entry["sha256"]:
            raise ValueError(f"Source checksum mismatch: {source_id}/{relative}")
        checksums[relative] = actual
    return {
        "id": source_id,
        "repo": metadata.get("repo"),
        "url": metadata.get("source_url") or metadata.get("card_url"),
        "revision": metadata.get("revision") or "sha256:" + next(iter(checksums.values())),
        "declared_license": metadata["license"],
        "license_note": metadata.get("license_note", ""),
        "files_sha256": checksums,
        "rights_review": "not_reviewed",
    }


def source_record(meta: dict, file: str, index: int, record_id: str, split: str) -> dict:
    return {
        "dataset_id": meta["id"],
        "revision": meta["revision"],
        "source_url": meta["url"],
        "source_file": file,
        "source_row_index": index,
        "record_id": str(record_id),
        "source_split": split,
        "declared_license": meta["declared_license"],
        "rights_review": "not_reviewed",
    }


def make_record(meta, file, index, record_id, upstream_split, candidate_split,
                operation, function_id, domain, language, task_input, reference,
                groups, evaluator, notes=None):
    origin = source_record(meta, file, index, record_id, upstream_split)
    # SciFact can associate one claim with several documents and stores train
    # and dev claims in different members of the same archive. Preserve both
    # split and the original claim/document ID to uniquely identify each pair.
    sample_id = (f"scifact:{upstream_split}:{record_id}" if meta["id"] == "scifact"
                 else f"{meta['id']}:{file}:{index}")
    return {
        "schema_version": "functional_atoms_review_v0.3",
        "sample_id": sample_id,
        "operation": operation,
        "function_id": function_id,
        "domain": domain,
        "language": language,
        "candidate_split": candidate_split,
        "source": origin,
        "group_keys": sorted(set(groups)),
        "input": task_input,
        "reference": reference,
        "evaluation": evaluator,
        "quality": {
            "reference_origin": "source_annotation",
            "review_status": "not_reviewed",
            "notes": notes or [],
        },
        "method_readiness": {
            "prompt_skill": "candidate_task_only",
            "sft": "source_reference_needs_review",
            "dpo": "missing_preference_pair",
            "nlft": "missing_candidate_correctness_feedback",
            "rl": "missing_reviewed_executable_reward",
        },
    }


def fields_ok(*values) -> bool:
    return all(isinstance(value, str) and value.strip() for value in values)


def convert_dolly(root, meta, rejected):
    rel = "databricks-dolly-15k.jsonl"
    for line_no, obj in read_jsonl(root / "data/raw/dolly_15k" / rel):
        if obj.get("category") != "summarization":
            continue
        instruction, context, target = (obj.get(x) for x in ("instruction", "context", "response"))
        if not fields_ok(instruction, context, target):
            rejected["dolly_missing_required"] += 1
            continue
        group = "dolly_context:" + stable_hash(normalized(context))
        yield make_record(meta, rel, line_no - 1, f"line:{line_no}", "unspecified", grouped_split(group),
            "produce", "summarization_given_material", "unknown", "en",
            {"instruction": instruction, "material": context}, {"output_text": target}, [group],
            {"method": "manual_or_independent_quality_review", "status": "not_implemented"},
            ["Original instructions and reference responses are not manually reviewed; document boundaries and article attribution may be incomplete."])


def convert_coedit(root, meta, rejected):
    source_dir = root / "data/raw/coedit"
    for split, candidate in [("train", "candidate_train"), ("validation", "candidate_validation")]:
        rel = f"{split}.jsonl"
        for line_no, obj in read_jsonl(source_dir / rel):
            src, tgt, task = obj.get("src"), obj.get("tgt"), obj.get("task")
            if not fields_ok(src, tgt, task) or obj.get("_id") is None:
                rejected["coedit_missing_required"] += 1
                continue
            # src already contains the original editing instruction and text.
            # Removing a prefix by guess can change the task, so it stays intact.
            prefix, sep, body = src.partition(":")
            groups = ["coedit_src:" + stable_hash(normalized(src))]
            if sep and body.strip():
                groups.append("coedit_body_heuristic:" + stable_hash(normalized(body)))
            yield make_record(meta, rel, line_no - 1, obj["_id"], split, candidate,
                "change", "coedit_" + task, "unknown", "en",
                {"instruction_and_text": src, "original_task": task}, {"edited_text": tgt}, groups,
                {"method": "manual_edit_and_preservation_review", "status": "not_implemented"},
                ["src contains both instruction and source text; no automatic split or protected spans are asserted."])


def convert_snli(root, meta, rejected):
    for split, candidate in [("train", "candidate_train"), ("validation", "candidate_validation"), ("test", "held_out")]:
        rel = f"plain_text/{split}-00000-of-00001.parquet"
        for index, obj in parquet_rows(root / "data/raw/snli" / rel):
            premise, hypothesis, label = obj.get("premise"), obj.get("hypothesis"), obj.get("label")
            if candidate == "held_out":
                if fields_ok(premise, hypothesis):
                    yield {"candidate_split": "held_out", "group_keys": ["snli_premise:" + stable_hash(normalized(premise))],
                           "input": {"premise": premise, "hypothesis": hypothesis}, "operation": "judge",
                           "source": {"dataset_id": "snli"}}
                continue
            if not fields_ok(premise, hypothesis) or label not in (0, 1, 2):
                rejected["snli_missing_or_unlabeled"] += 1
                continue
            relation = {0: "entailment", 1: "neutral", 2: "contradiction"}[label]
            yield make_record(meta, rel, index, f"row:{index}", split, candidate,
                "judge", "nli_sentence_relation", "image_caption", "en",
                {"instruction": "Given the premise, classify whether the hypothesis is entailed, neutral, or contradictory.",
                 "premise": premise, "hypothesis": hypothesis},
                {"label": relation, "source_label": label, "evidence_span_status": "not_annotated"},
                ["snli_premise:" + stable_hash(normalized(premise))],
                {"method": "label_accuracy", "status": "not_implemented"},
                ["SNLI is sentence-level NLI. No evidence spans or explanation were provided; neutral does not mean false."])


def convert_scifact(root, meta, rejected):
    rel = "data.tar.gz"
    archive_path = root / "data/raw/scifact" / rel
    with tarfile.open(archive_path, "r:gz") as archive:
        corpus = {}
        for _, obj in archive_jsonl(archive, "data/corpus.jsonl"):
            corpus[str(obj["doc_id"])] = obj
        for split, candidate in [("train", "candidate_train"), ("dev", "candidate_validation")]:
            member = f"data/claims_{split}.jsonl"
            for line_no, obj in archive_jsonl(archive, member):
                if not fields_ok(obj.get("claim")) or obj.get("id") is None:
                    rejected["scifact_missing_claim"] += 1
                    continue
                if not obj.get("evidence"):
                    rejected["scifact_claims_without_annotated_evidence_not_exported"] += 1
                    continue
                for doc_id, evidence_groups in obj["evidence"].items():
                    doc = corpus.get(str(doc_id))
                    labels = {item.get("label") for item in evidence_groups}
                    if not doc or not isinstance(doc.get("abstract"), list) or len(labels) != 1 or not labels <= {"SUPPORT", "CONTRADICT"}:
                        rejected["scifact_invalid_doc_or_labels"] += 1
                        continue
                    evidence_sets = []
                    invalid = False
                    for evidence in evidence_groups:
                        indexes = evidence.get("sentences")
                        if not isinstance(indexes, list) or not indexes or any(not isinstance(i, int) or i < 0 or i >= len(doc["abstract"]) for i in indexes):
                            invalid = True
                            break
                        evidence_sets.append([f"s{i}" for i in indexes])
                    if invalid or not evidence_sets or not all(fields_ok(s) for s in doc["abstract"]):
                        rejected["scifact_invalid_evidence_spans"] += 1
                        continue
                    record = make_record(meta, rel, line_no - 1, f"claim:{obj['id']}:doc:{doc_id}", split, candidate,
                        "judge", "evidence_relation_with_evidence", "biomedicine", "en",
                        {"instruction": "Given the abstract, decide whether it supports or contradicts the claim and identify the relevant sentence IDs.",
                         "claim": obj["claim"], "document_id": str(doc_id), "title": doc.get("title", ""),
                         "sentences": [{"id": f"s{i}", "text": sentence} for i, sentence in enumerate(doc["abstract"])]},
                        {"label": "supported" if "SUPPORT" in labels else "refuted", "evidence_sets": evidence_sets},
                        ["scifact_claim:" + str(obj["id"]), "scifact_doc:" + str(doc_id)],
                        {"method": "label_and_alternative_evidence_sets", "status": "not_implemented"},
                        ["Source-annotated evidence sentence groups; scientific abstracts may have separate rights.",
                         "Only annotated SUPPORT/CONTRADICT claim-document pairs are exported; no insufficient-evidence negatives are invented."])
                    record["source"]["archive_member"] = member
                    record["source"]["evidence_corpus_member"] = "data/corpus.jsonl"
                    yield record


def convert_arc(root, meta, rejected):
    for config in ("ARC-Challenge", "ARC-Easy"):
        for split, candidate in [("train", "candidate_train"), ("validation", "candidate_validation"), ("test", "held_out")]:
            rel = f"{config}/{split}-00000-of-00001.parquet"
            for index, obj in parquet_rows(root / "data/raw/ai2_arc" / rel):
                if candidate == "held_out":
                    if fields_ok(obj.get("question")):
                        groups = ["arc_question:" + stable_hash(normalized(obj["question"]))]
                        if fields_ok(obj.get("id")):
                            groups.append("arc_id:" + obj["id"])
                        yield {"candidate_split": "held_out", "group_keys": groups,
                               "input": {"question": obj["question"]}, "operation": "choose"}
                    continue
                choices = obj.get("choices") or {}
                texts, labels = choices.get("text"), choices.get("label")
                answer = str(obj.get("answerKey") or "")
                if (not fields_ok(obj.get("question"), obj.get("id"), answer)
                    or not isinstance(texts, list) or not isinstance(labels, list)
                    or len(texts) != len(labels) or len(texts) < 2
                    or not all(fields_ok(x) for x in texts + labels)
                    or len(set(labels)) != len(labels) or answer not in labels):
                    rejected["arc_invalid_candidate_or_answer"] += 1
                    continue
                yield make_record(meta, rel, index, obj["id"], split, candidate,
                    "choose", "multiple_choice", "science_exam", "en",
                    {"instruction": "Choose the best answer to the question.", "question": obj["question"],
                     "candidates": [{"id": k, "text": v} for k, v in zip(labels, texts)]},
                    {"answer_id": answer, "explanation_status": "not_annotated"},
                    ["arc_question:" + stable_hash(normalized(obj["question"])), "arc_id:" + obj["id"]],
                    {"method": "candidate_id_accuracy", "status": "not_implemented"},
                    ["The answer choice is from the source; no supporting evidence, explanation, or abstention label is invented."])


def convert_ceval(root, meta, rejected):
    paths = sorted(p for p in (root / "data/raw/ceval").glob("*/*.parquet") if p.name.startswith(("dev-", "val-", "test-")))
    for path in paths:
        subject = path.parent.name
        source_split = path.name.split("-", 1)[0]
        candidate = "candidate_validation" if source_split == "val" else "held_out"
        rel = str(path.relative_to(root / "data/raw/ceval")).replace(os.sep, "/")
        for index, obj in parquet_rows(path):
            question, answer = obj.get("question"), obj.get("answer")
            if candidate == "held_out":
                if fields_ok(question):
                    yield {
                        "candidate_split": "held_out",
                        "group_keys": ["ceval_question:" + stable_hash(normalized(question))],
                        "input": {"question": question}, "operation": "choose",
                    }
                continue
            if not fields_ok(question, answer) or answer not in ("A", "B", "C", "D") or not all(fields_ok(obj.get(k)) for k in "ABCD"):
                rejected["ceval_invalid_candidate_or_answer"] += 1
                continue
            explanation = obj.get("explanation")
            reference = {"answer_id": answer, "explanation_status": "source_provided" if fields_ok(explanation) else "not_annotated"}
            if fields_ok(explanation):
                reference["explanation"] = explanation
            yield make_record(meta, rel, index, f"{subject}:{obj.get('id', index)}", source_split, candidate,
                "choose", "multiple_choice", subject, "zh",
                {"instruction": "请从候选项中选择最合适的答案。", "question": question,
                 "candidates": [{"id": key, "text": obj[key]} for key in "ABCD"]},
                reference, ["ceval_question:" + stable_hash(normalized(question))],
                {"method": "candidate_id_accuracy", "status": "not_implemented"},
                ["C-Eval val is reserved for evaluation, not training; source rights and answers require review."])


def convert_wiki_zh(root, meta, rejected):
    rel = "20231101.zh/train-00000-of-00006.parquet"
    for index, obj in parquet_rows(root / "data/raw/wikipedia_zh_20231101" / rel):
        article_id = obj.get("id")
        if not fields_ok(article_id, obj.get("text"), obj.get("url")):
            rejected["wiki_zh_missing_article_fields"] += 1
            continue
        if int(stable_hash(ACTIVE_SEED + article_id)[:8], 16) % 100 != 0:
            continue
        paragraphs = [p.strip() for p in obj["text"].split("\n\n") if p.strip()]
        included = []
        size = 0
        for paragraph in paragraphs:
            if size + len(paragraph) > 1800:
                break
            included.append(paragraph)
            size += len(paragraph) + 2
            if size >= 500:
                break
        text = "\n\n".join(included)
        if len(text) < 200:
            rejected["wiki_zh_no_suitable_complete_paragraph"] += 1
            continue
        years = [m.group() for m in re.finditer(r"(?<!\d)(?:1[0-9]{3}|20[0-8][0-9]|209[0-8])(?!\d)", text)]
        years = sorted({year for year in years if text.count(year) == 1})
        if not years:
            rejected["wiki_zh_no_unique_year"] += 1
            continue
        old = years[int(stable_hash(ACTIVE_SEED + article_id + ":year")[:8], 16) % len(years)]
        new = str(int(old) + 1)
        target = text.replace(old, new, 1)
        if old not in text or target == text:
            raise ValueError("Rule did not change a unique year")
        group = "wiki_article:" + article_id
        row = make_record(meta, rel, index, article_id, "train", grouped_split(group),
            "change", "counterfactual_exact_year_edit", "unknown", "zh",
            {"instruction": f"以下是编辑练习，不用于表述事实。请只将原文中的“{old}”替换为“{new}”，其他内容逐字保留，只输出修改后的完整文本。",
             "original_text": text, "requested_old": old, "requested_new": new},
            {"edited_text": target}, [group, "wiki_text:" + stable_hash(normalized(text))],
            {"method": "exact_string_edit", "status": "rule_specification_not_implemented"},
            ["Counterfactual synthetic edit for an editing exercise: the changed year is not an asserted fact.",
             "The article belongs to the selected Wikipedia snapshot; source attribution and rights require review.",
             "Only a unique 4-digit year in selected complete paragraphs is replaced; no human review has occurred."])
        row["source"]["article_url"] = obj["url"]
        row["source"]["article_title"] = obj.get("title", "")
        row["quality"]["reference_origin"] = "deterministic_rule"
        row["construction"] = {"method": "rule", "name": "unique_year_plus_one", "version": "1", "counterfactual": True}
        row["method_readiness"]["sft"] = "rule_generated_needs_review"
        row["method_readiness"]["dpo"] = "rule_noop_preference_preview_needs_review"
        yield row


CONVERTERS = {
    "dolly_15k": convert_dolly, "coedit": convert_coedit, "snli": convert_snli,
    "scifact": convert_scifact, "ai2_arc": convert_arc, "ceval": convert_ceval,
    "wikipedia_zh_20231101": convert_wiki_zh,
}


def expected_files(root: Path, source_id: str) -> list[str]:
    if source_id == "dolly_15k": return ["databricks-dolly-15k.jsonl"]
    if source_id == "coedit": return ["train.jsonl", "validation.jsonl"]
    if source_id == "scifact": return ["data.tar.gz"]
    if source_id == "wikipedia_zh_20231101": return ["20231101.zh/train-00000-of-00006.parquet"]
    if source_id == "snli": return [f"plain_text/{s}-00000-of-00001.parquet" for s in ("train", "validation", "test")]
    if source_id == "ai2_arc": return [f"{c}/{s}-00000-of-00001.parquet" for c in ("ARC-Challenge", "ARC-Easy") for s in ("train", "validation", "test")]
    if source_id == "ceval":
        base = root / "data/raw/ceval"
        files = [str(p.relative_to(base)).replace(os.sep, "/") for p in sorted(base.glob("*/*.parquet")) if p.name.startswith(("dev-", "val-", "test-"))]
        if not files:
            raise ValueError("No C-Eval validation files found")
        return files
    raise ValueError(f"Unknown source: {source_id}")


def exact_input_fingerprint(record: dict) -> str:
    obj = record["input"]
    if record["operation"] == "choose":
        return stable_hash("choose:" + normalized(obj["question"]))
    if record["source"]["dataset_id"] == "dolly_15k":
        return stable_hash("produce:" + normalized(obj["material"]))
    if record["source"]["dataset_id"] == "coedit":
        return stable_hash("change:" + normalized(obj["instruction_and_text"]))
    if record["source"]["dataset_id"] == "wikipedia_zh_20231101":
        return stable_hash("change:" + normalized(obj["original_text"]) + ":" + obj["requested_old"])
    if record["source"]["dataset_id"] == "snli":
        return stable_hash("judge:" + normalized(obj["premise"]) + "\n" + normalized(obj["hypothesis"]))
    return stable_hash("judge:" + normalized(obj["claim"]) + "\n" + normalized(" ".join(x["text"] for x in obj["sentences"])))


def round_robin_ceval(records: list[dict], cap: int, seed: str) -> list[dict]:
    queues = collections.defaultdict(list)
    for record in records:
        queues[record["domain"]].append(record)
    for queue in queues.values():
        queue.sort(key=lambda row: stable_hash(seed + row["sample_id"]))
    subjects = sorted(queues, key=lambda x: stable_hash(seed + x))
    selected = []
    while len(selected) < cap and subjects:
        next_subjects = []
        for subject in subjects:
            if queues[subject] and len(selected) < cap:
                selected.append(queues[subject].pop())
            if queues[subject]:
                next_subjects.append(subject)
        subjects = next_subjects
    return selected


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def validate_record(record: dict) -> None:
    required = {"sample_id", "operation", "function_id", "domain", "language", "candidate_split", "source", "group_keys", "input", "reference", "quality", "method_readiness"}
    if not required.issubset(record) or record["operation"] not in {"produce", "judge", "choose", "change"}:
        raise ValueError(f"Invalid review record: {record.get('sample_id')}")
    if record["candidate_split"] not in {"candidate_train", "candidate_validation"} or not record["group_keys"]:
        raise ValueError(f"Invalid split or grouping: {record['sample_id']}")
    if record["operation"] == "choose":
        options = record["input"]["candidates"]
        ids = [item["id"] for item in options]
        if len(ids) != len(set(ids)) or record["reference"]["answer_id"] not in ids:
            raise ValueError(f"Candidate ID mismatch: {record['sample_id']}")
    if record["function_id"] == "evidence_relation_with_evidence":
        ids = {item["id"] for item in record["input"]["sentences"]}
        if any(not set(group).issubset(ids) for group in record["reference"]["evidence_sets"]):
            raise ValueError(f"Evidence reference mismatch: {record['sample_id']}")


def build(root: Path, config_path: Path, output: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset version: {output}")
    if config["dataset_id"] != "functional_atoms_review" or config["version"] != "v0.3" or config["seed"] != ACTIVE_SEED:
        raise ValueError("Unexpected dataset ID or version")
    rejected = collections.Counter()
    sources = {}
    all_records = []
    eligible_counts = {}
    for setting in config["sources"]:
        source_id = setting["id"]
        meta = load_source(root, source_id, expected_files(root, source_id))
        sources[source_id] = meta
        rows = list(CONVERTERS[source_id](root, meta, rejected))
        eligible_counts[source_id] = collections.Counter(row["candidate_split"] for row in rows)
        all_records.extend(rows)
        print(f"READ {source_id}: {len(rows)} structurally eligible rows", flush=True)

    held_out_scifact_claims = set()
    with tarfile.open(root / "data/raw/scifact/data.tar.gz", "r:gz") as archive:
        for _, row in archive_jsonl(archive, "data/claims_test.jsonl"):
            if fields_ok(row.get("claim")):
                held_out_scifact_claims.add(normalized(row["claim"]))

    # Detect known leakage using ALL eligible source records before subsampling.
    group_splits = collections.defaultdict(set)
    fingerprint_splits = collections.defaultdict(set)
    for row in all_records:
        for key in row["group_keys"]:
            group_splits[key].add(row["candidate_split"])
        fingerprint_splits[exact_input_fingerprint(row)].add(row["candidate_split"])

    buckets = collections.defaultdict(list)
    for row in all_records:
        if row["candidate_split"] == "held_out":
            continue
        if row["source"]["dataset_id"] == "scifact" and normalized(row["input"]["claim"]) in held_out_scifact_claims:
            rejected["scifact_held_out_exact_claim"] += 1
            continue
        if any(len(group_splits[key]) > 1 for key in row["group_keys"]):
            rejected[row["source"]["dataset_id"] + "_cross_split_known_group"] += 1
            continue
        if len(fingerprint_splits[exact_input_fingerprint(row)]) > 1:
            rejected[row["source"]["dataset_id"] + "_cross_split_exact_input"] += 1
            continue
        buckets[(row["source"]["dataset_id"], row["candidate_split"])].append(row)

    selected = []
    seen_inputs = set()
    selected_counts = {}
    for setting in config["sources"]:
        source = setting["id"]
        for split in ("candidate_train", "candidate_validation"):
            pool = sorted(buckets[(source, split)], key=lambda r: stable_hash(config["seed"] + r["sample_id"]))
            unique = []
            for row in pool:
                fingerprint = exact_input_fingerprint(row)
                if fingerprint in seen_inputs:
                    rejected[source + "_exact_input_duplicate"] += 1
                    continue
                seen_inputs.add(fingerprint)
                unique.append(row)
            cap = setting["cap_per_split"]
            chosen = round_robin_ceval(unique, cap, config["seed"]) if source == "ceval" else unique[:cap]
            selected.extend(chosen)
            selected_counts[f"{source}/{split}"] = len(chosen)
            print(f"SELECT {source}/{split}: {len(chosen)} of {len(unique)}", flush=True)

    selected.sort(key=lambda r: (r["candidate_split"], r["operation"], r["sample_id"]))
    if not selected or any(r["quality"]["review_status"] != "not_reviewed" for r in selected):
        raise ValueError("Invalid selection or review status")
    sample_ids = [row["sample_id"] for row in selected]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample IDs; fix source mapping before exporting")
    for row in selected:
        validate_record(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + ".staging-", dir=output.parent))
    try:
        (stage / "master").mkdir()
        (stage / "views").mkdir()
        (stage / "review").mkdir()
        write_jsonl(stage / "master/tasks.jsonl", selected)
        for split in ("candidate_train", "candidate_validation"):
            rows = [r for r in selected if r["candidate_split"] == split]
            # Evaluation requests deliberately omit references, source metadata and scores.
            requests = [{"sample_id": r["sample_id"], "operation": r["operation"], "function_id": r["function_id"], "input": r["input"]} for r in rows]
            write_jsonl(stage / f"views/{split}_requests.jsonl", requests)
            # This is an annotation-review preview, not an approved SFT training set.
            previews = [{"sample_id": r["sample_id"], "input": r["input"], "source_reference": r["reference"], "review_status": "not_reviewed"} for r in rows]
            write_jsonl(stage / f"views/{split}_source_reference_preview.jsonl", previews)
        pairs = []
        for row in selected:
            if row["candidate_split"] != "candidate_train" or row["function_id"] != "counterfactual_exact_year_edit":
                continue
            old, new = row["input"]["requested_old"], row["input"]["requested_new"]
            pairs.append({"sample_id": row["sample_id"], "input": row["input"],
                "chosen": row["reference"]["edited_text"], "rejected": row["input"]["original_text"],
                "preference_source": "deterministic_rule", "review_status": "not_reviewed",
                "rationale": f"The chosen text changes the unique {old} to {new}; the rejected text leaves it unchanged.",
                "limitations": "No-op negative generated by a rule, not a model; correctness and source rights need human review."})
        write_jsonl(stage / "views/candidate_train_rule_preference_preview.jsonl", pairs)
        review_rows = []
        grouped = collections.defaultdict(list)
        for row in selected:
            grouped[(row["source"]["dataset_id"], row["candidate_split"])].append(row)
        for key in sorted(grouped):
            choices = sorted(grouped[key], key=lambda r: stable_hash(config["seed"] + "review:" + r["sample_id"]))[:5]
            for row in choices:
                review_rows.append({"sample_id": row["sample_id"], "source": key[0], "candidate_split": key[1],
                    "check_input_contract": "unreviewed", "check_source_reference": "unreviewed", "check_evidence": "unreviewed",
                    "check_rights": "unreviewed", "reviewer": None, "notes": None})
        write_jsonl(stage / "review/review_queue.jsonl", review_rows)
        readable = ["# 功能样本人工审阅队列", "", "材料来自原始数据，参考输出可能来自上游标注或确定性规则，均未经人工审核；请对照来源、参考和许可。", ""]
        for entry in review_rows:
            row = next(r for r in grouped[(entry["source"], entry["candidate_split"])] if r["sample_id"] == entry["sample_id"])
            readable.extend([f"## {row['sample_id']}", "", f"功能：{row['operation']} / {row['function_id']}；语言：{row['language']}；划分：{row['candidate_split']}", "",
                             f"参考来源：{row['quality']['reference_origin']}；来源声明许可：{row['source']['declared_license']}；许可核查：{row['source']['rights_review']}", "",
                             "### 输入", "", "```json", json.dumps(row["input"], ensure_ascii=False, indent=2), "```", "",
                             "### 参考输出（待核查）", "", "```json", json.dumps(row["reference"], ensure_ascii=False, indent=2), "```", "",
                             "### 审阅", "", "- 合同和输入：待核查", "- 参考输出与依据：待核查", "- 来源及许可：待核查", ""])
        (stage / "review/review_samples.md").write_text("\n".join(readable), encoding="utf-8")
        counts = {
            "total": len(selected),
            "eligible_before_quarantine_by_source_split": {key: dict(value) for key, value in eligible_counts.items()},
            "by_source_split": selected_counts,
            "by_operation": dict(collections.Counter(r["operation"] for r in selected)),
            "by_language": dict(collections.Counter(r["language"] for r in selected)),
            "by_candidate_split": dict(collections.Counter(r["candidate_split"] for r in selected)),
            "structural_rejections_or_quarantines": dict(sorted(rejected.items())),
            "review_queue_rows": len(review_rows),
            "rule_preference_preview_rows": len(pairs),
        }
        write_json(stage / "review/counts.json", counts)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {
            "dataset_id": config["dataset_id"], "version": config["version"],
            "status": "source_mapped_unreviewed_research_preview",
            "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "generator": {"script": "scripts/build_functional_atoms_review.py", "version": VERSION,
                          "sha256": file_hash(Path(__file__)), "config_sha256": file_hash(config_path)},
            "selection": config["selection"], "seed": config["seed"], "split_policy": config["split_policy"],
            "sources": sources, "counts": counts, "artifacts_sha256": artifacts,
            "scope_and_limitations": [
                "Not an approved or manually reviewed training dataset; source labels and licensing need review.",
                "Only rule-generated no-op preference previews are present, not human-reviewed DPO pairs; no model-based NLFT feedback or executable RL rewards are synthesized.",
                "No final test split; C-Eval validation is held out from training and C-Eval dev/test are used only to detect matching records.",
                "Exact matches and known groups are checked; paraphrase, upstream cross-dataset and pretraining contamination remain possible.",
                "Original source and corpus licenses differ, including non-commercial and share-alike terms; redistribution not cleared.",
                "SNLI and ARC/C-Eval are mostly short or classification-like; their single labels do not demonstrate evidence-grounded reasoning.",
                "Domain unknown is preserved where the source does not identify it; cross-domain generalization has not been established.",
                "Wikipedia-based year changes are explicitly counterfactual editing exercises, never factual assertions; only the first shard is sampled.",
                "This review-specific schema is distinct from data_record_v0_1.schema.json."
            ],
        }
        write_json(stage / "manifest.json", manifest)
        os.rename(stage, output)
    except BaseException:
        print(f"Build did not complete; staging directory retained for inspection: {stage}", file=sys.stderr)
        raise
    print("OUTPUT", output, flush=True)
    print(json.dumps(counts, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data/functional_atoms_review_v0_3.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/functional_atoms_review/v0.3")
    args = parser.parse_args()
    build(args.root.resolve(), args.config.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
