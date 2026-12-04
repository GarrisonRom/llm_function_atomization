#!/usr/bin/env python3
"""Prepare exploratory same-conversation, four-function candidate views.

This makes no claim that reference targets, rights, or near duplicates were
independently reviewed. It never reads the task test or final-test references.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
SOURCE = ROOT / "data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review"
PRIOR = ROOT / "data/processed/gradient_process_candidates/v0.6_natural_sft_exploration"
OUT = ROOT / "data/processed/gradient_process_candidates/matched_natural_controls_20261123_v0_1"
OPS = ("produce", "judge", "choose", "change")
SEED = "natural-matched-controls-20261123-v0.1"
MAX_TOTAL, MIN_TARGET, MAX_TARGET, MAX_PROMPT_CHARS = 1536, 24, 384, 12000


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def key(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(text.split()) if isinstance(text, str) else ""


def main():
    spec = importlib.util.spec_from_file_location("natural_filter", ROOT / "scripts/prepare_function_process_sft_experiment_v0_2.py")
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    source_manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    src = SOURCE / "candidate_train.jsonl.gz"
    if sha(src) != source_manifest["files"][src.name]["sha256"]:
        raise ValueError("source manifest hash mismatch")
    prior_manifest = json.loads((PRIOR / "manifest.json").read_text(encoding="utf-8"))
    excluded = set()
    prior_paths = []
    for split in ("candidate_train", "candidate_validation"):
        path = PRIOR / (split + ".jsonl.gz")
        if sha(path) != prior_manifest["selection"][split]["sha256"]:
            raise ValueError("prior hash mismatch")
        prior_paths.append(path)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            excluded.update(json.loads(line)["context_group"] for line in f)
    observed = BASE / "gradient_capture/plan/private_selection.jsonl"
    training = BASE / "data_manifest/expert_train.jsonl"
    for path in (observed, training):
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                excluded.update(k for k in row.get("group_keys", []) if isinstance(k, str) and k.startswith("context:"))
    tokenizer_path = ROOT / "models/base/qwen3_1_7b"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    variants, stats = defaultdict(lambda: defaultdict(list)), Counter()
    with gzip.open(src, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); op = r.get("operation"); flags = r.get("selection_flags", {})
            if op not in OPS or r.get("candidate_split") != "candidate_train":
                stats["not_train_or_function"] += 1; continue
            group = r.get("context_group")
            if not group or group in excluded:
                stats["known_prior_context"] += 1; continue
            if r.get("source_domain") not in ("general", "multilingual") or not flags.get("has_selected_target") or not flags.get("preference_signs_agree", True):
                stats["domain_or_target"] += 1; continue
            if r.get("scope_flags", {}).get("math_or_puzzle_cue_anywhere_in_context") or helper.exam_cue(r["input"]["context"]):
                stats["math_exam_flag"] += 1; continue
            target = r.get("target")
            if not isinstance(target, str) or not 80 <= len(target) <= 3000:
                stats["target_char_length"] += 1; continue
            if op == "choose" and helper.comparison_reference_issue(target):
                stats["choose_reference_issue"] += 1; continue
            if op in ("judge", "choose") and r["source_domain"] == "general" and helper.lexical_anchor_count(r) < 2:
                stats["weak_english_lexical_anchor"] += 1; continue
            text = json.dumps(r, ensure_ascii=False)
            if any(ch == "\ufffd" or 0x80 <= ord(ch) <= 0x9f for ch in text):
                stats["replacement_or_c1_character"] += 1; continue
            variants[group][op].append(r)
    groups = [g for g, ops in variants.items() if set(ops) == set(OPS)]
    groups.sort(key=lambda g: (key(SEED, "group", g), g))
    stats["prefilter_four_function_groups"] = len(groups)
    selected, rejected_groups, by_language, by_split = [], [], Counter(), Counter()
    alignment = Counter()
    for group in groups:
        chosen = []
        for op in OPS:
            alternatives = sorted(variants[group][op], key=lambda r: (key(SEED, "variant", r["sample_id"]), r["sample_id"]))
            picked = None
            for r in alternatives:
                prompt = helper.render(r)
                if len(prompt) > MAX_PROMPT_CHARS:
                    stats["prompt_chars_too_long/" + op] += 1; continue
                prompt_ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(r["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
                if not (MIN_TARGET <= len(ids) <= MAX_TARGET and len(prompt_ids) + len(ids) <= MAX_TOTAL):
                    stats["token_bounds_failed/" + op] += 1; continue
                picked = (r, prompt, prompt_ids, ids); break
            if picked is None:
                stats["group_missing_valid/" + op] += 1
                rejected_groups.append({"context_group": group, "reason": "missing_valid_view", "operation": op})
                break
            chosen.append(picked)
        if len(chosen) != 4:
            continue
        contexts = [json.dumps(x[0]["input"]["context"], ensure_ascii=False, sort_keys=True, separators=(",", ":")) for x in chosen]
        if len(set(contexts)) != 1:
            stats["same_group_nonidentical_context"] += 1
            rejected_groups.append({"context_group": group, "reason": "same_group_nonidentical_context",
                                    "sample_ids": [x[0]["sample_id"] for x in chosen]})
            continue
        if len({x[0]["source_domain"] for x in chosen}) != 1:
            stats["mixed_domain"] += 1
            rejected_groups.append({"context_group": group, "reason": "mixed_domain"})
            continue
        r0, r1, r2, r3 = (x[0] for x in chosen)
        target, judge, edit = normalized(r0["target"]), normalized(r1["input"]["response"]), normalized(r3["input"]["original_response"])
        candidates = {normalized(c["text"]) for c in r2["input"]["candidates"]}
        alignment["produce_in_choose"] += int(target in candidates)
        alignment["judge_in_choose"] += int(judge in candidates)
        alignment["edit_in_choose"] += int(edit in candidates)
        alignment["all_same_candidate"] += int(target == judge == edit and target in candidates)
        bucket = int(key(SEED, "split", group)[:16], 16) / 2**64
        partition = "discovery_candidate" if bucket < .70 else "development_candidate" if bucket < .85 else "confirmation_candidate"
        by_language[str(r0.get("source_language_field", "missing"))] += 1
        by_split[partition] += 1
        for r, prompt, prompt_ids, ids in chosen:
            selected.append({"sample_id": r["sample_id"], "context_group": group, "operation": r["operation"],
                "partition": partition, "source": r["source"], "source_dataset": r["source"]["dataset_id"],
                "source_domain": r["source_domain"], "source_language_field": r.get("source_language_field"),
                "task_family": r.get("subtask"), "target_provenance": r.get("target_provenance"),
                "selection_flags": r["selection_flags"], "source_review_status": r.get("review"),
                "input": r["input"], "prompt": prompt, "target": r["target"],
                "material_sha256": hashlib.sha256(contexts[0].encode("utf-8")).hexdigest(),
                "tokenized": {"input_ids": prompt_ids + ids, "prompt_length": len(prompt_ids),
                              "answer_length": len(ids) - 1, "eos_in_training": True, "eos_in_span": False}})
    if not selected:
        raise ValueError("no matched candidates survived")
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / "candidate_views.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    rejected_path = OUT / "rejected_groups.jsonl"
    with rejected_path.open("x", encoding="utf-8", newline="\n") as f:
        for r in rejected_groups:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {"status": "candidate_only_semantics_rights_and_near_duplicates_unreviewed",
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "source_file_sha256": sha(src), "source_manifest_sha256": sha(SOURCE / "manifest.json"),
        "prior_files_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [*prior_paths, observed, training]},
        "tokenizer_sha256": sha(tokenizer_path / "tokenizer.json"), "script_sha256": sha(Path(__file__)),
        "helper_sha256": sha(ROOT / "scripts/prepare_function_process_sft_experiment_v0_2.py"),
        "limits": {"prompt_plus_target_max": MAX_TOTAL, "target_including_eos_min": MIN_TARGET,
                   "target_including_eos_max": MAX_TARGET, "prompt_char_max": MAX_PROMPT_CHARS},
        "groups": len(selected) // 4, "rows": len(selected), "groups_by_partition": dict(by_split),
        "groups_by_unverified_language_field": dict(by_language), "exact_text_alignment": dict(alignment),
        "filter_counts": dict(stats), "known_excluded_context_keys": len(excluded),
        "candidate_views_sha256": sha(path), "rejected_groups_sha256": sha(rejected_path),
        "limitations": ["one source only; cross-source validation not yet possible",
            "same conversation is not necessarily the same candidate response or identical task context",
            "targets and language fields not semantically reviewed; source-declared CC BY 4.0 not independently verified",
            "exact known context exclusions do not detect paraphrases, translations, or model pretraining exposure",
            "selection and materials are exploratory; partitions are not a frozen final test"]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("status", "groups", "rows", "groups_by_partition",
        "groups_by_unverified_language_field", "exact_text_alignment", "filter_counts")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
