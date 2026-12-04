#!/usr/bin/env python3
"""Freeze a source-aware v0.7 train/validation/test partition and add tasks.

No model is trained or evaluated. The final test references are separated from
requests and remain unreviewed. Public benchmarks may be in pretraining data.
"""
from __future__ import annotations

import collections
import csv
import datetime
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import tempfile

import build_functional_atoms_review_v0_3 as base
import build_functional_atoms_scale_v0_6 as old

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data/functional_atoms_v0_7.json"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.7"
SEED = "functional-atoms-frozen-2026-11-14"
SCHEMA = "functional_atoms_v0.7"


def normalized(text):
    return base.normalized(text) if isinstance(text, str) else ""


def h(value):
    return base.stable_hash(value)


def rank(value):
    return int(h(SEED + value), 16)


def load_meta(source, files):
    return base.load_source(ROOT, source, files)


def make(meta, rel, index, origin_id, split, operation, function, domain, language, inp, ref, groups, notes, upstream_split=None):
    row = base.make_record(meta, rel, index, origin_id, upstream_split or split, split, operation, function, domain,
                           language, inp, ref, groups, {"method": "source_reference_review", "status": "not_implemented"}, notes)
    row["schema_version"] = SCHEMA
    return row


def heldout_records(sources, rejected):
    rel = "plain_text/test-00000-of-00001.parquet"
    for index, obj in base.parquet_rows(ROOT / "data/raw/snli" / rel):
        p, q, label = obj.get("premise"), obj.get("hypothesis"), obj.get("label")
        if not base.fields_ok(p, q) or label not in (0, 1, 2):
            rejected["snli_test_invalid"] += 1
            continue
        yield make(sources["snli"], rel, index, f"row:{index}", "test", "judge", "nli_sentence_relation", "image_caption", "en",
                   {"instruction": "Given the premise, classify whether the hypothesis is entailed, neutral, or contradictory.", "premise": p, "hypothesis": q},
                   {"label": {0: "entailment", 1: "neutral", 2: "contradiction"}[label], "evidence_span_status": "not_annotated"},
                   ["snli_premise:" + h(normalized(p))], ["Public source test split; not proof of pretraining independence."])
    for part in ("test_r1", "test_r2", "test_r3"):
        rel = f"plain_text/{part}-00000-of-00001.parquet"
        for index, obj in base.parquet_rows(ROOT / "data/raw/anli" / rel):
            p, q, label = obj.get("premise"), obj.get("hypothesis"), obj.get("label")
            if not base.fields_ok(p, q) or label not in (0, 1, 2):
                rejected["anli_test_invalid"] += 1
                continue
            ref = {"label": {0: "entailment", 1: "neutral", 2: "contradiction"}[label], "reason_status": "source_not_provided"}
            if base.fields_ok(obj.get("reason")):
                ref.update({"annotator_reason": obj["reason"], "reason_status": "source_provided_unreviewed"})
            yield make(sources["anli"], rel, index, obj.get("uid", f"row:{index}"), "test", "judge", "adversarial_nli_relation", "unknown", "en",
                       {"instruction": "Given the premise, classify whether the hypothesis is entailed, neutral, or contradictory.", "premise": p, "hypothesis": q},
                       ref, ["anli_premise:" + h(normalized(p))], ["Source test label and any explanation are unreviewed."])
    for config in ("ARC-Easy", "ARC-Challenge"):
        rel = f"{config}/test-00000-of-00001.parquet"
        for index, obj in base.parquet_rows(ROOT / "data/raw/ai2_arc" / rel):
            q, choices, answer = obj.get("question"), obj.get("choices") or {}, str(obj.get("answerKey") or "")
            text, labels = choices.get("text"), choices.get("label")
            if (not base.fields_ok(q, answer) or not isinstance(text, list) or not isinstance(labels, list)
                or len(text) != len(labels) or len(text) < 2 or not all(base.fields_ok(x) for x in text + labels)
                or len(set(labels)) != len(labels) or answer not in labels):
                rejected["arc_test_invalid"] += 1
                continue
            yield make(sources["ai2_arc"], rel, index, obj.get("id", f"row:{index}"), "test", "choose", "multiple_choice", "science_exam", "en",
                       {"instruction": "Choose the best answer to the question.", "question": q,
                        "candidates": [{"id": k, "text": v} for k, v in zip(labels, text)]},
                       {"answer_id": answer, "explanation_status": "not_annotated"},
                       ["arc_question:" + h(normalized(q))], ["Knowledge question without supplied supporting evidence."])
    for dialect, language in (("eng_Latn", "en"), ("zho_Hans", "zh-Hans"), ("zho_Hant", "zh-Hant")):
        rel = f"data/{dialect}.jsonl"
        for line_no, obj in base.read_jsonl(ROOT / "data/raw/belebele_zh_en" / rel):
            passage, q, link = obj.get("flores_passage"), obj.get("question"), obj.get("link")
            answer = str(obj.get("correct_answer_num") or "")
            choices = [obj.get(f"mc_answer{i}") for i in range(1, 5)]
            number = obj.get("question_number")
            if not base.fields_ok(passage, q, link, answer) or answer not in "1234" or len(answer) != 1 or not all(base.fields_ok(x) for x in choices) or number is None:
                rejected["belebele_test_invalid"] += 1
                continue
            group = "belebele_question:" + h(link + "#" + str(number))
            row = make(sources["belebele_zh_en"], rel, line_no - 1, f"{link}#{number}", "test", "choose",
                       "grounded_reading_choice", "multidomain_reading", language,
                       {"instruction": "Answer the question using the passage; select one candidate.", "passage": passage, "question": q,
                        "candidates": [{"id": str(i), "text": v} for i, v in enumerate(choices, 1)]},
                       {"answer_id": answer, "explanation_status": "not_annotated"}, [group],
                       ["Translations share the source link and question number; source answers require review."])
            row["source"].update({"passage_url": link, "question_number": number, "source_dialect": dialect})
            yield row
    rel = "main/test-00000-of-00001.parquet"
    for index, obj in base.parquet_rows(ROOT / "data/raw/gsm8k" / rel):
        question, answer = obj.get("question"), obj.get("answer")
        if not base.fields_ok(question, answer) or "####" not in answer:
            rejected["gsm8k_test_invalid"] += 1
            continue
        final = answer.rsplit("####", 1)[1].strip()
        if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", final):
            rejected["gsm8k_test_non_numeric"] += 1
            continue
        yield make(sources["gsm8k"], rel, index, f"row:{index}", "test", "produce", "math_word_problem", "math", "en",
                   {"instruction": "Solve the problem and provide a final numeric answer.", "question": question},
                   {"output_text": answer, "final_number": final}, ["gsm8k_question:" + h(normalized(question))],
                   ["Source numerical answer and reasoning are unreviewed; exact number alone is not a full reasoning assessment."])
    rel = "1.0.0/test-00000-of-00001.parquet"
    for index, obj in base.parquet_rows(ROOT / "data/raw/cnn_dailymail_1_0_subset_v0_7" / rel):
        article, highlights = obj.get("article"), obj.get("highlights")
        if not base.fields_ok(article, highlights):
            rejected["cnn_test_missing_fields"] += 1
            continue
        yield make(sources["cnn_dailymail_1_0_subset_v0_7"], rel, index, obj.get("id", f"row:{index}"), "test", "produce", "summarization_given_material", "news", "en",
                   {"instruction": "Summarize the article using only the information it contains.", "material": article},
                   {"output_text": highlights}, ["cnn_article:" + h(normalized(article))],
                   ["Anonymized source news article and highlights; quality and underlying rights are unreviewed."])

    # MGSM releases the same 250 problems in the same order in eleven files.
    # Link every translation to its English GSM8K question and verify alignment.
    langs = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
    mgsm = {}
    for language in langs:
        rel = f"mgsm_{language}.tsv"
        with (ROOT / "data/raw/mgsm_official" / rel).open(encoding="utf-8", newline="") as stream:
            mgsm[language] = list(csv.reader(stream, delimiter="\t"))
        if len(mgsm[language]) != 250 or any(len(row) != 2 or not base.fields_ok(*row) for row in mgsm[language]):
            raise ValueError(f"Unexpected MGSM shape for {language}")
    gsm_test = {normalized(obj["question"]) for _, obj in base.parquet_rows(ROOT / "data/raw/gsm8k/main/test-00000-of-00001.parquet")}
    for index, (english_question, english_answer) in enumerate(mgsm["en"]):
        if normalized(english_question) not in gsm_test:
            raise ValueError(f"MGSM English question is not in the source GSM8K test: {index}")
        if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", english_answer):
            raise ValueError(f"Unexpected MGSM numeric answer: {index}")
        for language in langs:
            question, answer = mgsm[language][index]
            if answer != english_answer:
                raise ValueError(f"MGSM answers are not aligned at {language}/{index}")
            rel = f"mgsm_{language}.tsv"
            row = make(sources["mgsm_official"], rel, index, f"problem:{index}:{language}", "test", "produce",
                       "math_word_problem_multilingual", "math", language,
                       {"instruction": "Solve the problem and provide a final numeric answer.", "question": question},
                       {"final_number": answer, "reasoning_status": "not_provided"},
                       ["gsm8k_question:" + h(normalized(english_question))],
                       ["Parallel translations of a GSM8K test problem; references and rights remain unreviewed.",
                        "No worked solution or evidence is supplied in this source."])
            row["source"]["aligned_problem_index"] = index
            yield row

    rel = "HumanEval.jsonl.gz"
    with gzip.open(ROOT / "data/raw/humaneval_official" / rel, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            obj = json.loads(line)
            if not all(base.fields_ok(obj.get(k)) for k in ("task_id", "prompt", "canonical_solution", "test", "entry_point")):
                rejected["humaneval_invalid"] += 1
                continue
            row = make(sources["humaneval_official"], rel, index, obj["task_id"], "test", "produce",
                       "complete_python_function", "python_code", "en",
                       {"instruction": "Complete the Python function by providing the missing function body.", "code_prompt": obj["prompt"]},
                       {"canonical_completion": obj["canonical_solution"], "test_code": obj["test"], "entry_point": obj["entry_point"]},
                       ["humaneval_task:" + obj["task_id"]],
                       ["Public test-only code benchmark; test execution is not implemented or performed here.",
                        "Public benchmark items may have appeared in model pretraining."])
            row["evaluation"] = {"method": "source_unit_tests", "status": "not_executed_or_independently_reviewed"}
            yield row


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        p = self.parent.setdefault(value, value)
        while p != self.parent[p]:
            p = self.parent[p]
        while self.parent[value] != p:
            nxt = self.parent[value]
            self.parent[value] = p
            value = nxt
        return p

    def add(self, values):
        if not values:
            raise ValueError("Record without group keys")
        first = self.find(values[0])
        for value in values[1:]:
            a, b = self.find(first), self.find(value)
            if a != b:
                lo, hi = sorted((a, b))
                self.parent[hi] = lo
                first = lo


def content_texts(row):
    inp = row["input"]
    for key in ("material", "passage", "question", "premise", "hypothesis", "claim", "original_text", "original_code", "code_prompt"):
        value = inp.get(key)
        if isinstance(value, str) and len(value) >= 20:
            yield value
    if isinstance(inp.get("instruction_and_text"), str):
        yield inp["instruction_and_text"]
    if isinstance(inp.get("sentences"), list):
        for item in inp["sentences"]:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and len(item["text"]) >= 20:
                yield item["text"]


def shingle_id(tokens):
    return hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest()


def all_shingles(text):
    words = normalized(text).split()
    for i in range(len(words) - 12):
        yield shingle_id(words[i:i + 13])


def anchors(text):
    words = normalized(text).split()
    if len(words) < 13:
        return []
    end = len(words) - 13
    return [shingle_id(words[i:i + 13]) for i in sorted({0, end // 2, end})]


def add_to_overlap_index(row, exact, grams):
    for text in content_texts(row):
        norm = normalized(text)
        if len(norm) >= 20:
            exact.add(h(norm))
            grams.update(all_shingles(text))


def overlaps(row, exact, grams):
    for text in content_texts(row):
        if h(normalized(text)) in exact or any(x in grams for x in anchors(text)):
            return True
    return False


def training_additions(sources, rejected):
    rel = "main/train-00000-of-00001.parquet"
    for index, obj in base.parquet_rows(ROOT / "data/raw/gsm8k" / rel):
        question, answer = obj.get("question"), obj.get("answer")
        if not base.fields_ok(question, answer) or "####" not in answer:
            rejected["gsm8k_train_invalid"] += 1
            continue
        final = answer.rsplit("####", 1)[1].strip()
        if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", final):
            rejected["gsm8k_train_non_numeric"] += 1
            continue
        group = "gsm8k_question:" + h(normalized(question))
        split = "candidate_validation" if rank(group) % 10 == 0 else "candidate_train"
        yield make(sources["gsm8k"], rel, index, f"row:{index}", split, "produce", "math_word_problem", "math", "en",
                   {"instruction": "Solve the problem and provide a final numeric answer.", "question": question},
                   {"output_text": answer, "final_number": final}, [group],
                   ["Original train rows are hash-split by question; answer and reasoning require review."], upstream_split="train")
    for part in ("train-00000-of-00003", "validation-00000-of-00001"):
        rel = f"1.0.0/{part}.parquet"
        split = "candidate_validation" if part.startswith("validation") else "candidate_train"
        for index, obj in base.parquet_rows(ROOT / "data/raw/cnn_dailymail_1_0_subset_v0_7" / rel):
            article, highlights = obj.get("article"), obj.get("highlights")
            if not base.fields_ok(article, highlights):
                rejected["cnn_train_missing_fields"] += 1
                continue
            yield make(sources["cnn_dailymail_1_0_subset_v0_7"], rel, index, obj.get("id", f"row:{index}"), split,
                       "produce", "summarization_given_material", "news", "en",
                       {"instruction": "Summarize the article using only the information it contains.", "material": article},
                       {"output_text": highlights}, ["cnn_article:" + h(normalized(article))],
                       ["Version 1.0.0 source text is anonymized; source highlights may contain unsupported information.",
                        "News article rights and source reference quality require independent review."],
                       upstream_split="validation" if part.startswith("validation") else "train")


def mutate_quote(quote, passage, sample_id):
    positions = [i for i, c in enumerate(quote) if c.isascii() and c.isalnum()]
    if positions:
        start = rank(sample_id) % len(positions)
        for offset in range(len(positions)):
            i = positions[(start + offset) % len(positions)]
            original = quote[i]
            alternatives = "0123456789" if original.isdigit() else ("ABCDEFGHIJKLMNOPQRSTUVWXYZ" if original.isupper() else "abcdefghijklmnopqrstuvwxyz")
            for candidate in alternatives:
                if candidate != original:
                    modified = quote[:i] + candidate + quote[i + 1:]
                    if modified not in passage:
                        return modified
    for suffix in ("•", "※", "◇"):
        modified = quote + suffix
        if modified not in passage:
            return modified
    return None


def quote_tasks(parent, rejected):
    inp, ref = parent["input"], parent["reference"]
    passage, quote = inp.get("passage"), ref.get("output_text")
    if not base.fields_ok(passage, quote) or len(quote) < 3 or quote not in passage:
        rejected["quote_invalid_parent"] += 1
        return []
    changed = mutate_quote(quote, passage, parent["sample_id"])
    if not changed or changed in passage:
        rejected["quote_no_nonmatching_variant"] += 1
        return []
    original_positions = []
    start = 0
    while True:
        i = passage.find(quote, start)
        if i < 0:
            break
        original_positions.append({"start_char": i, "end_char": i + len(quote)})
        start = i + 1
    result = []
    for label, candidate in (("present", quote), ("absent", changed)):
        row = {"schema_version": SCHEMA, "sample_id": parent["sample_id"] + ":quote_judge:" + label,
               "operation": "judge", "function_id": "exact_quote_in_passage", "domain": parent["domain"],
               "language": parent["language"], "candidate_split": parent["candidate_split"],
               "source": parent["source"], "group_keys": parent["group_keys"],
               "input": {"instruction": "Decide whether the quote occurs exactly, character for character, in the passage. Return present or absent; for present give a character span.",
                         "passage": passage, "quote": candidate},
               "reference": {"label": label, "evidence_spans": original_positions if label == "present" else []},
               "evaluation": {"method": "exact_substring_and_character_span", "status": "rule_specified_not_implemented"},
               "quality": {"reference_origin": "deterministic_rule", "review_status": "not_reviewed",
                           "notes": ["Tests literal quote matching only; absence of a quote does not imply factual contradiction."]},
               "construction": {"name": "quote_mutation", "version": "1", "parent_sample_id": parent["sample_id"], "variant": label},
               "method_readiness": {"prompt_skill": "candidate_task_only", "sft": "rule_generated_needs_review",
                                    "dpo": "missing_preference_pair", "nlft": "missing_candidate_correctness_feedback", "rl": "missing_reviewed_executable_reward"}}
        result.append(row)
    correct_first = rank(parent["sample_id"] + ":order") % 2 == 0
    candidates = [{"id": "A", "text": quote if correct_first else changed},
                  {"id": "B", "text": changed if correct_first else quote}]
    choose = {"schema_version": SCHEMA, "sample_id": parent["sample_id"] + ":quote_choose",
              "operation": "choose", "function_id": "choose_exact_quote_in_passage", "domain": parent["domain"],
              "language": parent["language"], "candidate_split": parent["candidate_split"],
              "source": parent["source"], "group_keys": parent["group_keys"],
              "input": {"instruction": "Choose the candidate that occurs exactly, character for character, in the passage.",
                        "passage": passage, "candidates": candidates},
              "reference": {"answer_id": "A" if correct_first else "B", "evidence_spans": original_positions},
              "evaluation": {"method": "exact_substring_choice", "status": "rule_specified_not_implemented"},
              "quality": {"reference_origin": "deterministic_rule", "review_status": "not_reviewed",
                          "notes": ["The negative is a programmatically altered quote and may be easier than realistic decision alternatives."]},
              "construction": {"name": "quote_mutation", "version": "1", "parent_sample_id": parent["sample_id"]},
              "method_readiness": {"prompt_skill": "candidate_task_only", "sft": "rule_generated_needs_review",
                                   "dpo": "missing_preference_pair", "nlft": "missing_candidate_correctness_feedback", "rl": "missing_reviewed_executable_reward"}}
    result.append(choose)
    return result


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def test_request(row):
    return {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
            "language": row["language"], "input": row["input"]}


def test_reference(row):
    return {"sample_id": row["sample_id"], "reference": row["reference"], "source": row["source"],
            "group_keys": row["group_keys"], "quality": row["quality"], "evaluation": row["evaluation"]}


def build():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config.get("version") != "v0.7" or config.get("seed") != SEED:
        raise ValueError("Unexpected v0.7 configuration")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    previous = ROOT / config["baseline"]
    manifest = json.loads((previous / "manifest.json").read_text(encoding="utf-8"))
    master = previous / "master/tasks.jsonl"
    if base.file_hash(master) != manifest["artifacts_sha256"]["master/tasks.jsonl"]:
        raise ValueError("v0.6 baseline checksum mismatch")
    decisions = json.loads((ROOT / config["audit_exclusions"]).read_text(encoding="utf-8"))
    excluded_ids = {x["sample_id"] for x in decisions["decisions"] if x["decision"] == "exclude"}
    rejected = collections.Counter()
    print("CHECK_SOURCE_FILES", flush=True)
    src_files = {
        "snli": ["plain_text/test-00000-of-00001.parquet"],
        "anli": [f"plain_text/test_r{i}-00000-of-00001.parquet" for i in (1, 2, 3)],
        "ai2_arc": [f"{c}/test-00000-of-00001.parquet" for c in ("ARC-Easy", "ARC-Challenge")],
        "belebele_zh_en": [f"data/{lang}.jsonl" for lang in ("eng_Latn", "zho_Hans", "zho_Hant")],
        "gsm8k": [f"main/{split}-00000-of-00001.parquet" for split in ("train", "test")],
        "mgsm_official": [f"mgsm_{lang}.tsv" for lang in ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")],
        "humaneval_official": ["HumanEval.jsonl.gz"],
        "cnn_dailymail_1_0_subset_v0_7": ["1.0.0/" + file + ".parquet" for file in (
            "train-00000-of-00003",
            "validation-00000-of-00001", "test-00000-of-00001")],
    }
    sources = {name: load_meta(name, files) for name, files in src_files.items()}
    print("LOAD_PUBLIC_HELDOUT", flush=True)
    heldout = list(heldout_records(sources, rejected))
    if not heldout:
        raise ValueError("No public heldout examples")
    by_source = collections.defaultdict(list)
    exact_test, shingle_test = set(), set()
    for row in heldout:
        by_source[row["source"]["dataset_id"]].append(row)
        add_to_overlap_index(row, exact_test, shingle_test)
    print("PUBLIC_HELDOUT", len(heldout), "EXACT_KEYS", len(exact_test), "13GRAMS", len(shingle_test), flush=True)

    official_selected = []
    caps = config["official_test_max_per_source"]
    # MGSM English rows repeat GSM8K test questions; retain their multilingual
    # group, and draw the additional GSM8K-only sample from the remainder.
    mgsm_english = {normalized(r["input"]["question"]) for r in by_source["mgsm_official"] if r["language"] == "en"}
    for source in ("snli", "anli", "ai2_arc", "cnn_dailymail_1_0_subset_v0_7", "gsm8k"):
        rows = by_source[source]
        if source == "gsm8k":
            rows = [r for r in rows if normalized(r["input"]["question"]) not in mgsm_english]
        cap = caps[source]
        if source in ("snli", "anli"):
            groups = collections.defaultdict(list)
            for row in rows:
                groups[row["reference"]["label"]].append(row)
            for label in ("entailment", "neutral", "contradiction"):
                if label not in groups:
                    raise ValueError(f"Missing label {label} for {source} official test")
                official_selected.extend(sorted(groups[label], key=lambda r: rank(r["sample_id"]))[:cap // 3])
        else:
            official_selected.extend(sorted(rows, key=lambda r: rank(r["sample_id"]))[:cap])
    bele = by_source["belebele_zh_en"]
    langs = ("en", "zh-Hans", "zh-Hant")
    lang_groups = {lang: {r["group_keys"][0] for r in bele if r["language"] == lang} for lang in langs}
    common = set.intersection(*(lang_groups[l] for l in langs))
    if not common:
        raise ValueError("No aligned Belebele source link/question groups in all three languages")
    selected_groups = set(sorted(common, key=rank)[:caps["belebele_zh_en_per_language"]])
    official_selected.extend(r for r in bele if r["group_keys"][0] in selected_groups)
    official_selected.extend(by_source["mgsm_official"])
    official_selected.extend(by_source["humaneval_official"])

    print("INDEX_BASELINE_GROUPS", flush=True)
    components = Components()
    with master.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            components.add(row["group_keys"])
    print("BASELINE_GROUP_KEYS", len(components.parent), flush=True)
    holdout_sources = set(config["local_test"]["sources"])
    fraction = config["local_test"]["group_fraction"]
    if not 0 < fraction < 1:
        raise ValueError("Invalid local test fraction")
    fractions = config["local_test"].get("source_group_fractions", {})
    if any(not 0 < value < 1 for value in fractions.values()):
        raise ValueError("Invalid source-specific local test fraction")
    def in_local_test_pool(row, component):
        source = row["source"]["dataset_id"]
        return rank("local-holdout:" + component) % 10000 < int(fractions.get(source, fraction) * 10000)

    local_heaps = collections.defaultdict(list)
    local_cap = config["local_test"]["max_per_function_language"]
    with master.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["candidate_split"] != "candidate_train" or row["source"]["dataset_id"] not in holdout_sources or row["sample_id"] in excluded_ids:
                continue
            component = components.find(row["group_keys"][0])
            if not in_local_test_pool(row, component):
                continue
            if overlaps(row, exact_test, shingle_test):
                rejected["local_test_overlaps_public_test"] += 1
                continue
            key = (row["function_id"], row["language"])
            item = (-rank("local-sample:" + row["sample_id"]), row["sample_id"], row)
            bucket = local_heaps[key]
            if len(bucket) < local_cap:
                heapq.heappush(bucket, item)
            elif item[0] > bucket[0][0]:
                heapq.heapreplace(bucket, item)
    local_selected = [item[2] for key in sorted(local_heaps) for item in sorted(local_heaps[key], key=lambda x: -x[0])]
    for row in local_selected:
        add_to_overlap_index(row, exact_test, shingle_test)
    print("LOCAL_TEST", len(local_selected), "13GRAMS", len(shingle_test), flush=True)

    blocked_components, reserved_components = set(), set()
    with master.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            component = components.find(row["group_keys"][0])
            if (row["candidate_split"] == "candidate_train" and row["source"]["dataset_id"] in holdout_sources
                and in_local_test_pool(row, component)):
                reserved_components.add(component)
            if overlaps(row, exact_test, shingle_test):
                blocked_components.add(component)
    print("RESERVED_COMPONENTS", len(reserved_components), "OVERLAP_COMPONENTS", len(blocked_components), flush=True)

    print("INDEX_NEW_SOURCE_GROUPS", flush=True)
    new_group_splits = collections.defaultdict(set)
    for row in training_additions(sources, rejected):
        new_group_splits[row["group_keys"][0]].add(row["candidate_split"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".v0.7.staging-", dir=OUTPUT.parent))
    counts, seen_ids, review_buckets = collections.Counter(), set(), collections.defaultdict(list)
    seen_group_splits = {}
    try:
        for name in ("master", "final_test", "views", "review"):
            (stage / name).mkdir()
        streams = {name: (stage / rel).open("w", encoding="utf-8", newline="\n") for name, rel in {
            "candidate_train": "master/candidate_train.jsonl", "candidate_validation": "master/candidate_validation.jsonl",
            "requests": "final_test/requests.jsonl", "references": "final_test/references.jsonl",
            "preferences": "views/candidate_train_preference_preview.jsonl"}.items()}

        def remember(row, split):
            sid = row["sample_id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample ID: {sid}")
            seen_ids.add(sid)
            if not row.get("group_keys"):
                raise ValueError(f"Missing group keys: {sid}")
            for group in row["group_keys"]:
                prior = seen_group_splits.setdefault(group, split)
                if prior != split:
                    raise ValueError(f"Group {group} crosses {prior} and {split}: {sid}")
            counts[(split, row["operation"], row["function_id"], row["language"], row["source"]["dataset_id"])] += 1

        def train_write(row):
            split = row["candidate_split"]
            if split not in ("candidate_train", "candidate_validation"):
                raise ValueError(f"Unexpected training split: {split}")
            if row["quality"]["review_status"] != "not_reviewed":
                raise ValueError("Unrecognized review status")
            row["schema_version"] = SCHEMA
            remember(row, split)
            write_line(streams[split], row)
            if split == "candidate_train" and "preference" in row:
                write_line(streams["preferences"], {"sample_id": row["sample_id"], "source": row["source"],
                           "group_keys": row["group_keys"], **row["preference"]})
            key = (row["operation"], row["function_id"], row["source"]["dataset_id"])
            bucket = review_buckets[key]
            priority = rank("review:" + row["sample_id"])
            item = (-priority, row["sample_id"], row)
            if len(bucket) < 3:
                heapq.heappush(bucket, item)
            elif item[0] > bucket[0][0]:
                heapq.heapreplace(bucket, item)

        def final_write(row):
            row["schema_version"] = SCHEMA
            remember(row, "final_test")
            write_line(streams["requests"], test_request(row))
            write_line(streams["references"], test_reference(row))

        print("WRITE_FROZEN_TEST", len(official_selected), len(local_selected), flush=True)
        for row in official_selected:
            final_write(row)
        for row in local_selected:
            row["candidate_split"] = "test"
            final_write(row)
            if row["function_id"] == "answer_from_given_passage":
                for derived in quote_tasks(row, rejected):
                    final_write(derived)

        print("WRITE_FILTERED_BASELINE", flush=True)
        with master.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["sample_id"] in excluded_ids:
                    rejected["manual_review_exclusion"] += 1
                    continue
                component = components.find(row["group_keys"][0])
                if component in reserved_components:
                    rejected["local_test_reserved_component"] += 1
                    continue
                if component in blocked_components:
                    rejected["public_or_local_test_overlap_component"] += 1
                    continue
                train_write(row)
                if (row["function_id"] == "answer_from_given_passage"
                    and rank("quote-select:" + row["sample_id"]) % 100 < config["training_additions"]["quote_parent_sample_percent"]):
                    for derived in quote_tasks(row, rejected):
                        train_write(derived)

        print("WRITE_NEW_SOURCE_RECORDS", flush=True)
        # The first pass counted malformed records. Do not count those twice on the second read.
        ignored_rejections = collections.Counter()
        for row in training_additions(sources, ignored_rejections):
            if len(new_group_splits[row["group_keys"][0]]) > 1:
                rejected["new_source_cross_split_group"] += 1
            elif overlaps(row, exact_test, shingle_test):
                rejected["new_source_heldout_overlap"] += 1
            else:
                train_write(row)
        for stream in streams.values():
            stream.close()
        review = [item[2] for key in sorted(review_buckets) for item in sorted(review_buckets[key], key=lambda x: -x[0])]
        with (stage / "review/samples.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in review:
                write_line(out, {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
                                 "source": row["source"], "input": row["input"], "reference": row["reference"],
                                 "review_status": "not_reviewed", "reviewer": None, "notes": None})
        flat = {"by_split_operation": {}, "by_split_function": {}, "by_split_language": {}, "by_split_source": {}}
        for (split, operation, function, language, source), n in counts.items():
            for name, key in (("by_split_operation", f"{split}/{operation}"), ("by_split_function", f"{split}/{function}"),
                              ("by_split_language", f"{split}/{language}"), ("by_split_source", f"{split}/{source}")):
                flat[name][key] = flat[name].get(key, 0) + n
        flat["rejected_or_reserved"] = dict(sorted(rejected.items()))
        flat["review_sample_count"] = len(review)
        flat["public_heldout_records_indexed"] = len(heldout)
        flat["public_test_selected"] = len(official_selected)
        flat["local_parent_test_selected"] = len(local_selected)
        flat["known_group_cross_split_count"] = 0  # remember() rejects any known key crossing splits.
        base.write_json(stage / "review/counts.json", flat)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): base.file_hash(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest_out = {
            "dataset_id": config["dataset_id"], "version": config["version"], "status": config["status"],
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": SEED,
            "generator_sha256": base.file_hash(Path(__file__)), "config_sha256": base.file_hash(CONFIG),
            "dependency_sha256": {
                "scripts/build_functional_atoms_review_v0_3.py": base.file_hash(Path(base.__file__)),
                "scripts/build_functional_atoms_scale_v0_6.py": base.file_hash(Path(old.__file__)),
            },
            "review_decisions_sha256": base.file_hash(ROOT / config["audit_exclusions"]),
            "baseline_master_sha256": manifest["artifacts_sha256"]["master/tasks.jsonl"],
            "inherited_sources": manifest["sources"], "added_or_heldout_sources": sources,
            "selection": config, "counts": flat, "artifacts_sha256": artifacts,
            "limits": [
                "Final test is a frozen project partition with source references pending review; no models were trained or evaluated.",
                "Public benchmark items can be in foundation-model pretraining; independence means separation from this project's v0.7 train and validation only.",
                "MGSM translations derive from GSM8K test problems; their shared English question identifies each parallel group, and the GSM8K-only test sample excludes them.",
                "v0.6 train/validation must not be mixed with v0.7: local test groups were reserved from v0.6 candidate training.",
                "Exact text and sampled 13-word anchor checks miss paraphrases, other languages without spaces, and many near duplicates.",
                "Label accuracy, license chains and article/repository rights need independent review; sample review is not a source-wide acceptance guarantee.",
                "Quote tasks test literal matching only, not semantic support or real-world factual correctness; altered negatives are synthetic.",
                "News sources are anonymized and source highlights may be unsupported; separate source copyright review is needed.",
                "CNN/DailyMail includes one of three original training shards plus the original validation/test files; the other shards were not fully downloaded.",
                "Source-scored versus human-ranked preferences remain distinct; neither is a verified correct answer.",
                "Aya auxiliary data are excluded because cross-source leakage checks are not complete."
            ]}
        base.write_json(stage / "manifest.json", manifest_out)
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("OUTPUT", OUTPUT, flush=True)
    print("COUNTS", json.dumps(flat, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    build()
