#!/usr/bin/env python3
"""Construct a large, English-majority and multilingual *unreviewed* task pool.

The output is a provenance-preserving research candidate, not a vetted release
or evidence that any training method works. Original held-out targets are not
exported; exact overlap checks cannot find paraphrases or pretraining leakage.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import tempfile

import build_functional_atoms_review_v0_3 as base

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "functional_atoms_scale_v0.6"
SEED = "functional-atoms-scale-2026-11-14"


def split_group(key):
    return "candidate_validation" if int(base.stable_hash(SEED + key)[:8], 16) % 10 == 0 else "candidate_train"


def source_paths(root, source, suffixes):
    meta = json.loads((root / "data/raw" / source / "SOURCE.json").read_text(encoding="utf-8"))
    files = [item.get("path", item.get("name")) for item in meta["files"]]
    paths = [p for p in files if p and any(p.endswith(s) for s in suffixes)]
    if not paths:
        raise ValueError(f"No expected data files for {source}")
    return sorted(paths)


def mk(meta, file, index, record_id, upstream_split, candidate_split, operation,
       function_id, domain, language, task_input, reference, groups, evaluator, notes):
    row = base.make_record(meta, file, index, record_id, upstream_split,
                           candidate_split, operation, function_id, domain, language,
                           task_input, reference, groups, evaluator, notes)
    row["schema_version"] = SCHEMA
    return row


def inherited(converter, root, meta, rejected):
    for row in converter(root, meta, rejected):
        if row["candidate_split"] != "held_out":
            row["schema_version"] = SCHEMA
        elif "source" not in row:
            row["source"] = {"dataset_id": meta["id"]}
        yield row


def convert_anli(root, meta, rejected):
    for part in ("train_r1", "train_r2", "train_r3", "dev_r1", "dev_r2", "dev_r3", "test_r1", "test_r2", "test_r3"):
        rel = f"plain_text/{part}-00000-of-00001.parquet"
        for index, obj in base.parquet_rows(root / "data/raw/anli" / rel):
            premise, hypothesis = obj.get("premise"), obj.get("hypothesis")
            if not base.fields_ok(premise, hypothesis):
                rejected["anli_missing_text"] += 1
                continue
            groups = ["anli_premise:" + base.stable_hash(base.normalized(premise))]
            # ANLI repeats premises across rounds. Official dev/test remain
            # held out, and the surviving official train premises receive a
            # reproducible project-level split for a usable validation set.
            split = split_group(groups[0]) if part.startswith("train") else "held_out"
            inp = {"instruction": "Given the premise, classify whether the hypothesis is entailed, neutral, or contradictory.",
                   "premise": premise, "hypothesis": hypothesis}
            if split == "held_out":
                yield {"candidate_split": split, "group_keys": groups, "input": inp,
                       "operation": "judge", "source": {"dataset_id": "anli"}}
                continue
            label = obj.get("label")
            if label not in (0, 1, 2):
                rejected["anli_invalid_label"] += 1
                continue
            ref = {"label": {0: "entailment", 1: "neutral", 2: "contradiction"}[label],
                   "source_label": label, "reason_status": "not_annotated"}
            if base.fields_ok(obj.get("reason")):
                ref["annotator_reason"] = obj["reason"]
                ref["reason_status"] = "source_provided_unreviewed"
            yield mk(meta, rel, index, obj.get("uid", f"row:{index}"), part, split,
                     "judge", "adversarial_nli_relation", "unknown", "en", inp, ref, groups,
                     {"method": "source_label_and_reason_review", "status": "not_implemented"},
                     ["Source-provided reason is not independently reviewed and is not a separately annotated evidence span."])


def convert_squad(root, meta, rejected):
    for part, split in (("train", "candidate_train"), ("validation", "candidate_validation")):
        rel = f"plain_text/{part}-00000-of-00001.parquet"
        for index, obj in base.parquet_rows(root / "data/raw/squad" / rel):
            context, question, title = obj.get("context"), obj.get("question"), obj.get("title")
            answers = obj.get("answers") or {}
            if not base.fields_ok(context, question, title) or not isinstance(answers, dict):
                rejected["squad_missing_fields"] += 1
                continue
            texts, starts = answers.get("text") or [], answers.get("answer_start") or []
            valid = []
            for text, start in zip(texts, starts):
                if base.fields_ok(text) and isinstance(start, int) and start >= 0 and context[start:start + len(text)] == text:
                    item = {"text": text, "start_char": start, "end_char": start + len(text)}
                    if item not in valid:
                        valid.append(item)
            if not valid:
                rejected["squad_no_matching_answer_span"] += 1
                continue
            groups = ["squad_title:" + base.stable_hash(base.normalized(title)),
                      "squad_context:" + base.stable_hash(base.normalized(context))]
            yield mk(meta, rel, index, obj.get("id", f"row:{index}"), part, split,
                     "produce", "answer_from_given_passage", "wikipedia", "en",
                     {"instruction": "Answer the question using only the provided passage.", "passage": context, "question": question},
                     {"output_text": valid[0]["text"], "acceptable_source_spans": valid}, groups,
                     {"method": "source_answer_span_review", "status": "not_implemented"},
                     ["Source answer spans were checked against the passage; semantic adequacy and source rights remain unreviewed."])


LANG = {"arabic": "ar", "bengali": "bn", "english": "en", "finnish": "fi",
        "indonesian": "id", "japanese": "ja", "korean": "ko", "russian": "ru",
        "swahili": "sw", "telugu": "te", "thai": "th"}


def convert_tydi(root, meta, rejected):
    paths = source_paths(root, "tydiqa_primary", (".parquet",))
    for rel in paths:
        part = "validation" if "/validation-" in rel else "train"
        split = "candidate_validation" if part == "validation" else "candidate_train"
        for index, obj in base.parquet_rows(root / "data/raw/tydiqa_primary" / rel):
            text, question = obj.get("document_plaintext"), obj.get("question_text")
            doc_url, title, lang = obj.get("document_url"), obj.get("document_title"), obj.get("language")
            if not base.fields_ok(text, question, doc_url, lang):
                rejected["tydi_missing_fields"] += 1
                continue
            data = text.encode("utf-8")
            candidates, ann = obj.get("passage_answer_candidates") or {}, obj.get("annotations") or {}
            ps, pe = candidates.get("plaintext_start_byte") or [], candidates.get("plaintext_end_byte") or []
            valid = []
            for ci, start, end, yes_no in zip(ann.get("passage_answer_candidate_index") or [],
                                              ann.get("minimal_answers_start_byte") or [],
                                              ann.get("minimal_answers_end_byte") or [], ann.get("yes_no_answer") or []):
                if yes_no not in ("NONE", None, ""):
                    continue
                if not all(isinstance(v, int) for v in (ci, start, end)) or ci < 0 or ci >= min(len(ps), len(pe)):
                    continue
                left, right = ps[ci], pe[ci]
                if not isinstance(left, int) or not isinstance(right, int) or not 0 <= left <= start < end <= right <= len(data):
                    continue
                try:
                    passage = data[left:right].decode("utf-8")
                    answer = data[start:end].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if not base.fields_ok(passage, answer) or answer not in passage:
                    continue
                valid.append((ci, passage, answer, left, right, start, end))
            if not valid:
                rejected["tydi_no_valid_minimal_answer_span"] += 1
                continue
            ci, passage, answer, left, right, start, end = valid[0]
            alternatives = []
            for c, _, a, l, r, s, e in valid:
                if c == ci and (a, s, e) not in [(v["text"], v["start_byte"], v["end_byte"]) for v in alternatives]:
                    alternatives.append({"text": a, "start_byte": s, "end_byte": e})
            groups = ["tydi_document:" + base.stable_hash(base.normalized(doc_url)),
                      "tydi_passage:" + base.stable_hash(base.normalized(passage))]
            row = mk(meta, rel, index, f"row:{index}", part, split,
                     "produce", "answer_from_given_passage", "wikipedia", LANG.get(lang, lang),
                     {"instruction": "Answer the question using only the provided passage, in the language of the question.",
                      "passage": passage, "question": question},
                     {"output_text": answer, "acceptable_source_spans": alternatives}, groups,
                     {"method": "source_answer_span_review", "status": "not_implemented"},
                     ["Offsets refer to UTF-8 bytes in the source document; first valid annotated passage selected.",
                      "Unanswerable and yes/no-only examples are excluded, not relabeled."])
            row["source"].update({"document_url": doc_url, "document_title": title, "source_language": lang,
                                  "passage_start_byte": left, "passage_end_byte": right})
            yield row


def convert_mmlu(root, meta, rejected):
    for part in ("auxiliary_train", "validation", "dev", "test"):
        rel = f"all/{part}-00000-of-00001.parquet"
        split = "candidate_train" if part == "auxiliary_train" else ("candidate_validation" if part == "validation" else "held_out")
        for index, obj in base.parquet_rows(root / "data/raw/mmlu_all" / rel):
            question = obj.get("question")
            if not base.fields_ok(question):
                rejected["mmlu_missing_question"] += 1
                continue
            group = "mmlu_question:" + base.stable_hash(base.normalized(question))
            if split == "held_out":
                yield {"candidate_split": split, "group_keys": [group], "input": {"question": question},
                       "operation": "choose", "source": {"dataset_id": "mmlu_all"}}
                continue
            options, answer = obj.get("choices"), obj.get("answer")
            if not isinstance(options, list) or len(options) < 2 or not all(base.fields_ok(x) for x in options) or not isinstance(answer, int) or not 0 <= answer < len(options):
                rejected["mmlu_invalid_options_or_answer"] += 1
                continue
            ids = [chr(ord("A") + i) for i in range(len(options))]
            yield mk(meta, rel, index, f"row:{index}", part, split, "choose", "multiple_choice",
                     obj.get("subject") or "unknown", "en",
                     {"instruction": "Choose the best answer to the question.", "question": question,
                      "candidates": [{"id": k, "text": v} for k, v in zip(ids, options)]},
                     {"answer_id": ids[answer], "explanation_status": "not_annotated"}, [group],
                     {"method": "candidate_id_accuracy", "status": "not_implemented"},
                     ["Knowledge exam without supplied evidence; accuracy mixes factual knowledge and choice."])


def heldout_mmlu_pro(root):
    for part in ("validation", "test"):
        rel = f"data/{part}-00000-of-00001.parquet"
        for _, obj in base.parquet_rows(root / "data/raw/mmlu_pro" / rel):
            question = obj.get("question")
            if base.fields_ok(question):
                yield {"candidate_split": "held_out", "group_keys": [], "input": {"question": question},
                       "operation": "choose", "source": {"dataset_id": "mmlu_pro"}}


def convert_ultrafeedback(root, meta, rejected):
    parts = ("train_prefs", "test_prefs", "test_gen", "test_sft")
    for part in parts:
        rel = f"data/{part}-00000-of-00001.parquet"
        for index, obj in base.parquet_rows(root / "data/raw/ultrafeedback" / rel):
            prompt = obj.get("prompt")
            if not base.fields_ok(prompt):
                rejected["ultra_missing_prompt"] += 1
                continue
            group = "ultra_prompt:" + base.stable_hash(base.normalized(prompt))
            if part != "train_prefs":
                yield {"candidate_split": "held_out", "group_keys": [group], "input": {"prompt": prompt},
                       "operation": "choose", "source": {"dataset_id": "ultrafeedback"}}
                continue
            chosen, rejected_messages = obj.get("chosen"), obj.get("rejected")
            sc, sr = obj.get("score_chosen"), obj.get("score_rejected")
            if (not isinstance(chosen, list) or not isinstance(rejected_messages, list)
                or len(chosen) < 2 or chosen[:-1] != rejected_messages[:-1]
                or not isinstance(chosen[-1], dict) or not isinstance(rejected_messages[-1], dict)
                or chosen[-1].get("role") != "assistant" or rejected_messages[-1].get("role") != "assistant"
                or not base.fields_ok(chosen[-1].get("content"), rejected_messages[-1].get("content"))
                or not isinstance(sc, (int, float)) or not isinstance(sr, (int, float))
                or not math.isfinite(sc) or not math.isfinite(sr) or sc <= sr
                or chosen[-1]["content"] == rejected_messages[-1]["content"]):
                rejected["ultra_invalid_or_tied_preference"] += 1
                continue
            better, worse = chosen[-1]["content"], rejected_messages[-1]["content"]
            better_first = int(base.stable_hash(SEED + str(obj.get("prompt_id") or prompt))[:8], 16) % 2 == 0
            candidates = [{"id": "A", "text": better if better_first else worse},
                          {"id": "B", "text": worse if better_first else better}]
            split = split_group(group)
            row = mk(meta, rel, index, obj.get("prompt_id") or f"row:{index}", part, split,
                     "choose", "source_scored_response_preference", "unknown", "und",
                     {"instruction": "Choose the stronger response to the conversation.",
                      "conversation": chosen[:-1], "candidates": candidates},
                     {"answer_id": "A" if better_first else "B", "score_chosen": sc, "score_rejected": sr,
                      "preference_source": "upstream_gpt4_overall_score", "explanation_status": "not_annotated"},
                     [group], {"method": "source_relative_preference", "status": "not_implemented"},
                     ["The source compares model-generated outputs using GPT-4 scores, not independent human preference.",
                      "A preferred response can still contain errors; language is not inferred."])
            row["quality"]["reference_origin"] = "source_model_scored_preference"
            row["method_readiness"]["dpo"] = "source_model_scored_pair_needs_review"
            row["preference"] = {"conversation": chosen[:-1], "chosen": better, "rejected": worse,
                                 "score_chosen": sc, "score_rejected": sr,
                                 "source": "upstream_gpt4_overall_score", "review_status": "not_reviewed"}
            yield row


def convert_oasst(root, meta, rejected):
    paths = source_paths(root, "oasst1", (".parquet",))
    for rel in paths:
        part = "validation" if "/validation-" in rel else "train"
        split = "candidate_validation" if part == "validation" else "candidate_train"
        messages = list(base.parquet_rows(root / "data/raw/oasst1" / rel))
        lookup = {obj.get("message_id"): obj for _, obj in messages if base.fields_ok(obj.get("message_id"))}
        by_parent = collections.defaultdict(list)
        for index, obj in messages:
            parent = lookup.get(obj.get("parent_id"))
            if (obj.get("role") != "assistant" or obj.get("deleted") or obj.get("synthetic")
                or obj.get("review_result") is not True or not isinstance(obj.get("rank"), int)
                or not base.fields_ok(obj.get("text"), obj.get("lang"))
                or not parent or parent.get("role") != "prompter" or parent.get("parent_id") is not None
                or parent.get("deleted") or parent.get("review_result") is not True
                or not base.fields_ok(parent.get("text"), parent.get("message_id"))):
                continue
            by_parent[parent["message_id"]].append((index, obj, parent))
        for parent_id, children in by_parent.items():
            # Avoid claiming a strict preference when the most-favored rank is tied.
            best_rank = min(item[1]["rank"] for item in children)
            best = [item for item in children if item[1]["rank"] == best_rank]
            worst_rank = max(item[1]["rank"] for item in children)
            if len(best) != 1 or worst_rank <= best_rank:
                rejected["oasst_no_unique_strict_preference"] += 1
                continue
            worst = [item for item in children if item[1]["rank"] == worst_rank]
            worst.sort(key=lambda item: base.stable_hash(SEED + item[1]["message_id"]))
            index, chosen, parent = best[0]
            other = worst[0][1]
            if chosen["text"] == other["text"]:
                rejected["oasst_identical_responses"] += 1
                continue
            better_first = int(base.stable_hash(SEED + parent_id)[:8], 16) % 2 == 0
            candidates = [{"id": "A", "text": chosen["text"] if better_first else other["text"]},
                          {"id": "B", "text": other["text"] if better_first else chosen["text"]}]
            prompt = parent["text"]
            tree = parent.get("message_tree_id") or parent_id
            groups = ["oasst_tree:" + tree, "oasst_prompt:" + base.stable_hash(base.normalized(prompt))]
            conversation = [{"role": "user", "content": prompt}]
            row = mk(meta, rel, index, f"parent:{parent_id}", part, split, "choose",
                     "source_human_ranked_response_preference", "unknown", parent.get("lang") or "und",
                     {"instruction": "Choose the stronger response to the conversation.",
                      "conversation": conversation, "candidates": candidates},
                     {"answer_id": "A" if better_first else "B", "rank_chosen": chosen["rank"],
                      "rank_rejected": other["rank"], "preference_source": "upstream_human_message_ranking",
                      "explanation_status": "not_annotated"}, groups,
                     {"method": "source_relative_preference", "status": "not_implemented"},
                     ["Ranking derives from source human annotation; it has not been independently reviewed for this task.",
                      "Relative preference does not guarantee that either response is factually correct or safe."])
            row["sample_id"] = f"oasst1:{part}:parent:{parent_id}"
            row["quality"]["reference_origin"] = "source_human_ranked_preference"
            row["method_readiness"]["dpo"] = "source_human_ranked_pair_needs_review"
            row["source"].update({"parent_message_id": parent_id, "chosen_message_id": chosen["message_id"],
                                  "rejected_message_id": other["message_id"], "message_tree_id": tree})
            row["preference"] = {"conversation": conversation, "chosen": chosen["text"], "rejected": other["text"],
                                 "rank_chosen": chosen["rank"], "rank_rejected": other["rank"],
                                 "source": "upstream_human_message_ranking", "review_status": "not_reviewed"}
            yield row


def convert_wiki(root, meta, rejected, fraction):
    rel = "20231101.zh/train-00000-of-00006.parquet"
    threshold = int(round(fraction * 100))
    if not 0 < threshold <= 100:
        raise ValueError("Invalid Wikipedia sampling fraction")
    for index, obj in base.parquet_rows(root / "data/raw/wikipedia_zh_20231101" / rel):
        article_id = obj.get("id")
        if not base.fields_ok(article_id, obj.get("text"), obj.get("url")):
            rejected["wiki_missing_fields"] += 1
            continue
        # Retain the same article-level train/validation split as v0.3.
        if int(base.stable_hash(base.ACTIVE_SEED + article_id)[:8], 16) % 100 >= threshold:
            continue
        paragraphs = [p.strip() for p in obj["text"].split("\n\n") if p.strip()]
        selected, size = [], 0
        for para in paragraphs:
            if size + len(para) > 1800:
                break
            selected.append(para)
            size += len(para) + 2
            if size >= 500:
                break
        text = "\n\n".join(selected)
        if len(text) < 200:
            rejected["wiki_no_suitable_paragraph"] += 1
            continue
        import re
        years = sorted({m.group() for m in re.finditer(r"(?<!\d)(?:1[0-9]{3}|20[0-8][0-9]|209[0-8])(?!\d)", text)
                        if text.count(m.group()) == 1})
        if not years:
            rejected["wiki_no_unique_year"] += 1
            continue
        old = years[int(base.stable_hash(base.ACTIVE_SEED + article_id + ":year")[:8], 16) % len(years)]
        new = str(int(old) + 1)
        group = "wiki_article:" + article_id
        row = mk(meta, rel, index, article_id, "train", base.grouped_split(group),
                 "change", "counterfactual_exact_year_edit", "unknown", "zh",
                 {"instruction": f"以下是编辑练习，不用于表述事实。请只将原文中的“{old}”替换为“{new}”，其他内容逐字保留，只输出修改后的完整文本。",
                  "original_text": text, "requested_old": old, "requested_new": new},
                 {"edited_text": text.replace(old, new, 1)},
                 [group, "wiki_text:" + base.stable_hash(base.normalized(text))],
                 {"method": "exact_string_edit", "status": "rule_specification_not_implemented"},
                 ["Counterfactual exact edit; the changed year is not a factual assertion.",
                  "Automatically generated and not manually reviewed."])
        row["source"].update({"article_url": obj["url"], "article_title": obj.get("title", "")})
        row["quality"]["reference_origin"] = "deterministic_rule"
        row["construction"] = {"method": "rule", "name": "unique_year_plus_one", "version": "1", "counterfactual": True}
        row["method_readiness"]["sft"] = "rule_generated_needs_review"
        yield row


class RepoComponents:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        parent = self.parent.setdefault(value, value)
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while self.parent[value] != parent:
            nxt = self.parent[value]
            self.parent[value] = parent
            value = nxt
        return parent

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            low, high = sorted((a, b))
            self.parent[high] = low


def convert_commitpack(root, meta, rejected):
    rel = "data/processed/commitpackft_python_permissive/data.jsonl"
    path = root / rel
    rows = []
    components = RepoComponents()
    for line_no, obj in base.read_jsonl(path):
        old, new, commit, subject, repos = (obj.get(k) for k in ("old_contents", "new_contents", "commit", "subject", "repos"))
        if (not base.fields_ok(old, new, commit, subject, repos, obj.get("license")) or old == new
            or len(old) > 80000 or len(new) > 80000):
            rejected["commitpack_missing_or_large_fields"] += 1
            continue
        names = sorted({name.strip() for name in repos.split(",") if name.strip()})
        if not names:
            rejected["commitpack_missing_repos"] += 1
            continue
        anchor = "commit:" + commit
        for name in names:
            components.union(anchor, "repo:" + name)
        rows.append((line_no, obj, anchor))
    for line_no, obj, anchor in rows:
        component = components.find(anchor)
        group = "commitpack_component:" + base.stable_hash(component)
        split = split_group(group)
        message = obj.get("message") if base.fields_ok(obj.get("message")) else obj["subject"]
        row = mk(meta, rel, line_no - 1, obj["commit"] + ":" + str(obj.get("old_file", "")), "unspecified", split,
                 "change", "code_edit_from_commit_description", "python_code", "und",
                 {"instruction": "Update the Python file according to the commit description; return the complete updated file.",
                  "commit_description": message, "original_code": obj["old_contents"]},
                 {"edited_code": obj["new_contents"]},
                 [group, "commitpack_commit:" + obj["commit"]],
                 {"method": "diff_and_behavior_review", "status": "not_implemented"},
                 ["The commit description may be incomplete, ambiguous, or depend on other files; no executable tests are provided.",
                  "Repository licenses are based on an upstream record field, not independently verified."])
        row["source"].update({"declared_license": obj["license"], "source_repositories": obj["repos"],
                              "commit": obj["commit"], "old_file": obj.get("old_file"), "new_file": obj.get("new_file")})
        yield row


def fingerprint(row):
    source = row["source"]["dataset_id"]
    inp = row["input"]
    norm = base.normalized
    if source in ("snli", "anli"):
        raw = "nli:" + norm(inp["premise"]) + "\n" + norm(inp["hypothesis"])
    elif source in ("squad", "tydiqa_primary"):
        raw = "grounded_qa:" + norm(inp["passage"]) + "\n" + norm(inp["question"])
    elif source in ("ultrafeedback", "oasst1"):
        prompt_key = next((k for k in row["group_keys"] if k.startswith(("ultra_prompt:", "oasst_prompt:"))), None)
        if prompt_key is None:
            raise ValueError(f"Missing preference prompt group: {source}")
        raw = "response_preference:" + prompt_key.split(":", 1)[1]
    elif row["operation"] == "choose":
        raw = "choose_question:" + norm(inp["question"])
    elif source == "scifact":
        raw = "scifact:" + norm(inp["claim"]) + "\n" + norm(" ".join(x["text"] for x in inp["sentences"]))
    elif source == "dolly_15k":
        raw = "summary:" + norm(inp["material"])
    elif source == "coedit":
        raw = "edit:" + norm(inp["instruction_and_text"])
    elif source == "wikipedia_zh_20231101":
        raw = "wiki_edit:" + norm(inp["original_text"]) + ":" + inp["requested_old"]
    elif source == "commitpackft_python":
        raw = "code_edit:" + norm(inp["original_code"]) + "\n" + norm(inp["commit_description"])
    else:
        raise ValueError(f"No fingerprint rule for {source}")
    return base.stable_hash(raw)


def source_metadata(root, source):
    if source in ("dolly_15k", "scifact", "snli", "ai2_arc", "ceval", "coedit", "wikipedia_zh_20231101"):
        expected = base.expected_files(root, source)
    elif source == "commitpackft_python":
        expected = ["data/python/data.jsonl"]
    else:
        expected = source_paths(root, source, (".parquet",))
    print("CHECK_SOURCE", source, len(expected), flush=True)
    meta = base.load_source(root, source, expected)
    if source == "commitpackft_python":
        filtered = json.loads((root / "data/processed/commitpackft_python_permissive/SOURCE.json").read_text(encoding="utf-8"))
        if filtered.get("source_sha256") != meta["files_sha256"]["data/python/data.jsonl"]:
            raise ValueError("CommitPack filtered manifest points to a different raw file")
        actual = base.file_hash(root / "data/processed/commitpackft_python_permissive/data.jsonl")
        if filtered.get("output_sha256") != actual:
            raise ValueError("CommitPack filtered file checksum mismatch")
        meta["filtered_manifest"] = filtered
    return meta


def write_aya_pool(root, stage, meta, rejected):
    base_path = root / "data/raw/aya_dataset"
    test_rel = "data/test-00000-of-00001.parquet"
    train_rel = "data/train-00000-of-00001.parquet"
    heldout = set()
    for _, obj in base.parquet_rows(base_path / test_rel):
        if base.fields_ok(obj.get("inputs")):
            heldout.add(base.stable_hash(base.normalized(obj["inputs"])))
    counts, seen = collections.Counter(), set()
    target = stage / "auxiliary/aya_multilingual_unclassified.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as out:
        for index, obj in base.parquet_rows(base_path / train_rel):
            prompt, response = obj.get("inputs"), obj.get("targets")
            if not base.fields_ok(prompt, response, obj.get("language_code")):
                rejected["aya_missing_fields"] += 1
                continue
            group = base.stable_hash(base.normalized(prompt))
            pair = base.stable_hash(base.normalized(prompt) + "\n" + base.normalized(response))
            if group in heldout:
                rejected["aya_heldout_exact_input"] += 1
                continue
            if pair in seen:
                rejected["aya_exact_pair_duplicate"] += 1
                continue
            seen.add(pair)
            split = split_group("aya_prompt:" + group)
            row = {"schema_version": "aya_unclassified_pool_v0.6", "sample_id": f"aya_dataset:{train_rel}:{index}",
                   "operation": "unassigned", "candidate_split": split, "group_key": "aya_prompt:" + group,
                   "language_code": obj["language_code"], "language": obj.get("language"),
                   "input": prompt, "source_reference": response, "annotation_type": obj.get("annotation_type"),
                   "source": base.source_record(meta, train_rel, index, f"row:{index}", "train"),
                   "quality": {"review_status": "not_reviewed", "task_mapping": "not_assigned"}}
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[(split, obj["language_code"])] += 1
    return {"total": sum(counts.values()),
            "by_split_language": {f"{s}/{lang}": n for (s, lang), n in sorted(counts.items())},
            "status": "separate unclassified multilingual instruction pool, not included in functional-task counts"}


def build(root, config_path, output):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset_id") != "functional_atoms_scale" or config.get("version") != "v0.6" or config.get("seed") != SEED:
        raise ValueError("Unexpected configuration identity")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset version: {output}")
    rejected = collections.Counter()
    sources, rows, eligible = {}, [], collections.Counter()
    converters = {
        "dolly_15k": lambda m: inherited(base.convert_dolly, root, m, rejected),
        "scifact": lambda m: inherited(base.convert_scifact, root, m, rejected),
        "snli": lambda m: inherited(base.convert_snli, root, m, rejected),
        "anli": lambda m: convert_anli(root, m, rejected),
        "squad": lambda m: convert_squad(root, m, rejected),
        "tydiqa_primary": lambda m: convert_tydi(root, m, rejected),
        "ai2_arc": lambda m: inherited(base.convert_arc, root, m, rejected),
        "ceval": lambda m: inherited(base.convert_ceval, root, m, rejected),
        "mmlu_all": lambda m: convert_mmlu(root, m, rejected),
        "ultrafeedback": lambda m: convert_ultrafeedback(root, m, rejected),
        "oasst1": lambda m: convert_oasst(root, m, rejected),
        "coedit": lambda m: inherited(base.convert_coedit, root, m, rejected),
        "commitpackft_python": lambda m: convert_commitpack(root, m, rejected),
        "wikipedia_zh_20231101": lambda m: convert_wiki(root, m, rejected, config["selection"]["wikipedia_first_shard_article_fraction"]),
    }
    for source in config["selection"]["per_source"]:
        meta = source_metadata(root, source)
        sources[source] = meta
        print("READ_SOURCE", source, flush=True)
        n = 0
        for row in converters[source](meta):
            row["_fingerprint"] = fingerprint(row)
            rows.append(row)
            eligible[(source, row["candidate_split"])] += 1
            n += 1
        print("READ_DONE", source, n, flush=True)
    sources["mmlu_pro"] = source_metadata(root, "mmlu_pro")
    for row in heldout_mmlu_pro(root):
        row["_fingerprint"] = fingerprint(row)
        rows.append(row)
        eligible[("mmlu_pro", "held_out")] += 1
    sources["aya_dataset"] = source_metadata(root, "aya_dataset")

    scifact_test_claims = set()
    with tarfile.open(root / "data/raw/scifact/data.tar.gz", "r:gz") as archive:
        for _, obj in base.archive_jsonl(archive, "data/claims_test.jsonl"):
            if base.fields_ok(obj.get("claim")):
                scifact_test_claims.add(base.normalized(obj["claim"]))

    print("CHECK_GROUP_SPLITS", len(rows), flush=True)
    group_splits, fingerprint_splits = collections.defaultdict(set), collections.defaultdict(set)
    for row in rows:
        for key in row["group_keys"]:
            group_splits[key].add(row["candidate_split"])
        fingerprint_splits[row["_fingerprint"]].add(row["candidate_split"])
    buckets = collections.defaultdict(list)
    for row in rows:
        split = row["candidate_split"]
        if split == "held_out":
            continue
        source = row["source"]["dataset_id"]
        if source == "scifact" and base.normalized(row["input"]["claim"]) in scifact_test_claims:
            rejected["scifact_heldout_exact_claim"] += 1
        elif any(len(group_splits[k]) > 1 for k in row["group_keys"]):
            rejected[source + "_cross_split_known_group"] += 1
        elif len(fingerprint_splits[row["_fingerprint"]]) > 1:
            rejected[source + "_cross_split_exact_input"] += 1
        else:
            buckets[(source, split)].append(row)
    del rows, group_splits, fingerprint_splits

    selected, seen, selected_counts = [], set(), {}
    for source, caps in config["selection"]["per_source"].items():
        for split in ("candidate_train", "candidate_validation"):
            cap = caps[split]
            pool = buckets.pop((source, split), [])
            pool.sort(key=lambda r: base.stable_hash(SEED + r["sample_id"]))
            taken = 0
            for row in pool:
                if taken >= cap:
                    break
                if row["_fingerprint"] in seen:
                    rejected[source + "_exact_input_duplicate"] += 1
                    continue
                seen.add(row["_fingerprint"])
                selected.append(row)
                taken += 1
            selected_counts[f"{source}/{split}"] = taken
            print("SELECT", source, split, taken, "of", len(pool), flush=True)
    sample_ids = [row["sample_id"] for row in selected]
    if not selected or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Empty selection or duplicate sample IDs")
    for row in selected:
        del row["_fingerprint"]
        base.validate_record(row)
    selected.sort(key=lambda r: (r["candidate_split"], r["operation"], r["sample_id"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + ".staging-", dir=output.parent))
    try:
        for folder in ("master", "views", "review", "auxiliary"):
            (stage / folder).mkdir()
        print("WRITE_MASTER", len(selected), flush=True)
        base.write_jsonl(stage / "master/tasks.jsonl", selected)
        for split in ("candidate_train", "candidate_validation"):
            current = [r for r in selected if r["candidate_split"] == split]
            requests = ({"sample_id": r["sample_id"], "operation": r["operation"],
                         "function_id": r["function_id"], "input": r["input"]} for r in current)
            previews = ({"sample_id": r["sample_id"], "input": r["input"], "source_reference": r["reference"],
                         "review_status": "not_reviewed"} for r in current)
            base.write_jsonl(stage / f"views/{split}_requests.jsonl", requests)
            base.write_jsonl(stage / f"views/{split}_source_reference_preview.jsonl", previews)
        prefs = ({"sample_id": r["sample_id"], "source": r["source"], "group_keys": r["group_keys"], **r["preference"]}
                 for r in selected if r["candidate_split"] == "candidate_train" and "preference" in r)
        base.write_jsonl(stage / "views/candidate_train_source_preference_preview.jsonl", prefs)
        pref_count = sum(1 for r in selected if r["candidate_split"] == "candidate_train" and "preference" in r)

        review_groups = collections.defaultdict(list)
        for row in selected:
            k = (row["source"]["dataset_id"], row["candidate_split"], row["function_id"], row["language"])
            if len(review_groups[k]) < 2:
                review_groups[k].append(row)
        queue, readable = [], ["# 大规模功能任务：抽样审阅", "", "以下为来源或规则生成的候选，尚未人工核查；偏好分数可能来自模型。", ""]
        for key in sorted(review_groups):
            for row in review_groups[key]:
                queue.append({"sample_id": row["sample_id"], "source": key[0], "candidate_split": key[1],
                              "function_id": key[2], "language": key[3], "check_input_contract": "unreviewed",
                              "check_source_reference": "unreviewed", "check_evidence": "unreviewed",
                              "check_rights": "unreviewed", "reviewer": None, "notes": None})
                readable.extend([f"## {row['sample_id']}", "", f"功能：{row['operation']} / {key[2]}；语言：{key[3]}；划分：{key[1]}", "",
                                 f"参考来源：{row['quality']['reference_origin']}；声明许可：{row['source']['declared_license']}；许可核查：not_reviewed", "",
                                 "### 输入", "", "```json", json.dumps(row["input"], ensure_ascii=False, indent=2), "```", "",
                                 "### 参考输出（待核查）", "", "```json", json.dumps(row["reference"], ensure_ascii=False, indent=2), "```", ""])
        base.write_jsonl(stage / "review/review_queue.jsonl", queue)
        (stage / "review/review_samples.md").write_text("\n".join(readable), encoding="utf-8")
        print("WRITE_AYA_UNCLASSIFIED", flush=True)
        aya_counts = write_aya_pool(root, stage, sources["aya_dataset"], rejected)
        counts = {
            "total_functional_tasks": len(selected),
            "eligible_before_quarantine": {f"{source}/{split}": n for (source, split), n in sorted(eligible.items())},
            "selected_by_source_split": selected_counts,
            "by_split_operation": {f"{a}/{b}": n for (a, b), n in sorted(collections.Counter((r["candidate_split"], r["operation"]) for r in selected).items())},
            "by_split_language": {f"{a}/{b}": n for (a, b), n in sorted(collections.Counter((r["candidate_split"], r["language"]) for r in selected).items())},
            "by_split_function": {f"{a}/{b}": n for (a, b), n in sorted(collections.Counter((r["candidate_split"], r["function_id"]) for r in selected).items())},
            "by_reference_origin": dict(collections.Counter(r["quality"]["reference_origin"] for r in selected)),
            "structural_rejections_or_quarantines": dict(sorted(rejected.items())),
            "training_preference_pairs_total": pref_count,
            "training_preference_pairs_by_origin": dict(collections.Counter(r["quality"]["reference_origin"]
                for r in selected if r["candidate_split"] == "candidate_train" and "preference" in r)),
            "review_queue_rows": len(queue), "auxiliary_aya": aya_counts,
        }
        base.write_json(stage / "review/counts.json", counts)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): base.file_hash(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {
            "dataset_id": config["dataset_id"], "version": config["version"], "schema_version": SCHEMA,
            "status": "source_mapped_unreviewed_research_candidates",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "generator": {"script": "scripts/build_functional_atoms_scale_v0_6.py", "sha256": base.file_hash(Path(__file__)),
                          "reused_v0_3_builder_sha256": base.file_hash(Path(base.__file__)), "config_sha256": base.file_hash(config_path)},
            "seed": SEED, "inherited_dolly_and_wikipedia_split_seed": base.ACTIVE_SEED,
            "selection": config["selection"], "split_policy": config["split_policy"], "sources": sources,
            "counts": counts, "artifacts_sha256": artifacts,
            "limitations": [
                "Candidates and source licenses have not been manually reviewed; not a released or approved training set.",
                "No final test set or model training; official test data are not exported and are used only for overlap checks.",
                "Exact and known-group checks do not prove absence of paraphrase, cross-source or base-model pretraining contamination.",
                "Aya instructions are a separate unclassified pool, not functional-operation labels or multilingual coverage for each operation; cross-source overlap with the main evaluation sets has not been resolved.",
                "UltraFeedback preferences are based on upstream GPT-4 scores and model-generated answers, not human judgments; ties excluded.",
                "OASST1 preferences derive from upstream human-annotated response ranks; quality and source rights remain unreviewed.",
                "SQuAD and TyDiQA use source-annotated answer spans; the first valid passage/answer is not the only possible acceptable answer.",
                "MMLU, ARC and C-Eval include knowledge questions without supplied evidence; their scores conflate knowledge with choice.",
                "SNLI is short NLI; its size must not be mistaken for equal functional diversity.",
                "ANLI validation is a project-level premise-group split of surviving source training data; official dev/test remain held out.",
                "CommitPack descriptions may be incomplete or require other files; record-level license fields and test behavior need review.",
                "Wikipedia year edits are counterfactual rule exercises, not factual claims; only one source shard is sampled.",
                "Source restrictions include non-commercial and share-alike terms; combined redistribution has not been cleared."
            ]}
        base.write_json(stage / "manifest.json", manifest)
        os.rename(stage, output)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("OUTPUT", output, flush=True)
    print("COUNTS", json.dumps(counts, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data/functional_atoms_scale_v0_6.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/functional_atoms_scale/v0.6")
    args = parser.parse_args()
    build(args.root.resolve(), args.config.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
