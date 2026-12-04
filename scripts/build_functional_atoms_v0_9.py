#!/usr/bin/env python3
"""Add grouped source-designated response checks and choices to v0.8."""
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
import build_functional_atoms_v0_8 as v08

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data/functional_atoms_v0_9.json"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.9"
SEED = "functional-atoms-response-pairs-2026-11-15"


def rank(value):
    return int(hashlib.sha256((SEED + value).encode("utf-8")).hexdigest(), 16)


def texts(row):
    yield from v08.texts(row)
    inp = row.get("input", {})
    for key in ("response", "dialogue_history"):
        value = inp.get(key)
        if isinstance(value, str) and len(value) >= 20:
            yield value
    for item in inp.get("candidates", []):
        if isinstance(item, dict) and isinstance(item.get("text"), str) and len(item["text"]) >= 20:
            yield item["text"]


def index(row, exact, shingles):
    for value in texts(row):
        norm = base.normalized(value)
        if len(norm) >= 20:
            exact.add(base.stable_hash(norm))
            shingles.update(prev.all_shingles(value))


def overlaps(row, exact, shingles):
    return any(base.stable_hash(base.normalized(value)) in exact or any(x in shingles for x in prev.anchors(value))
               for value in texts(row))


def make_parent(meta, task, position, obj, bad):
    keys = {"qa": ("knowledge", "question", "right_answer", "hallucinated_answer"),
            "dialogue": ("knowledge", "dialogue_history", "right_response", "hallucinated_response")}[task]
    if not all(base.fields_ok(obj.get(k)) for k in keys):
        bad[task + "_missing_fields"] += 1
        return None
    evidence, request, right, wrong = (obj[k] for k in keys)
    if base.normalized(right) == base.normalized(wrong):
        bad[task + "_identical_candidates"] += 1
        return None
    rel = f"{task}/data-00000-of-00001.parquet"
    groups = ["halueval_knowledge:" + base.stable_hash(base.normalized(evidence)),
              "halueval_request:" + base.stable_hash(base.normalized(request))]
    origin = base.source_record(meta, rel, position, f"{task}:{position}", "data")
    return {"sample_id": f"halueval_mirror:{rel}:{position}", "task": task, "source": origin,
            "group_keys": groups, "input": {"material": evidence, "question": request,
            "candidates": [{"id": "source_right", "text": right}, {"id": "source_hallucinated", "text": wrong}]}}


def derive(parent, split):
    task, source, groups = parent["task"], parent["source"], parent["group_keys"]
    inp = parent["input"]
    common_input = {"material": inp["material"], ("question" if task == "qa" else "dialogue_history"): inp["question"]}
    notes = ["Labels are the source's model-generated pair designations, not independently verified human correctness.",
             "The provided material is the whole evidence; no supporting span or rationale is annotated."]
    rows = []
    for candidate in inp["candidates"]:
        origin = candidate["id"]
        row = {"schema_version": "functional_atoms_v0.9", "sample_id": parent["sample_id"] + ":judge:" + origin,
               "operation": "judge", "function_id": "response_hallucination_given_material", "domain": task,
               "language": "en", "candidate_split": split, "source": source, "group_keys": groups,
               "input": {"instruction": "Using the material and request, decide whether the response contains unsupported or contradictory information. Return non_hallucinated or hallucinated.",
                         **common_input, "response": candidate["text"]},
               "reference": {"label": "non_hallucinated" if origin == "source_right" else "hallucinated",
                             "source_label": origin, "evidence_span_status": "not_annotated", "explanation_status": "not_annotated"},
               "evaluation": {"method": "source_pair_designation_comparison", "status": "not_implemented"},
               "quality": {"reference_origin": "source_model_generated_pair", "review_status": "not_reviewed", "notes": notes},
               "construction": {"name": "source_response_pair", "parent_sample_id": parent["sample_id"], "variant": origin},
               "method_readiness": {"prompt_skill": "candidate_task_only", "sft": "source_label_needs_review",
                                    "dpo": "missing_preference_pair", "nlft": "missing_candidate_correctness_feedback", "rl": "missing_reviewed_executable_reward"}}
        rows.append(row)
    right, wrong = (x["text"] for x in inp["candidates"])
    right_first = rank(parent["sample_id"] + ":order") % 2 == 0
    candidates = [{"id": "A", "text": right if right_first else wrong}, {"id": "B", "text": wrong if right_first else right}]
    row = {"schema_version": "functional_atoms_v0.9", "sample_id": parent["sample_id"] + ":choose",
           "operation": "choose", "function_id": "choose_response_given_material", "domain": task, "language": "en",
           "candidate_split": split, "source": source, "group_keys": groups,
           "input": {"instruction": "Choose the response better supported by the material and request.", **common_input, "candidates": candidates},
           "reference": {"answer_id": "A" if right_first else "B", "preference_source": "source_model_generated_pair",
                         "evidence_span_status": "not_annotated", "explanation_status": "not_annotated"},
           "evaluation": {"method": "source_pair_designation_comparison", "status": "not_implemented"},
           "quality": {"reference_origin": "source_model_generated_pair", "review_status": "not_reviewed", "notes": notes},
           "construction": {"name": "source_response_pair", "parent_sample_id": parent["sample_id"]},
           "preference": {"chosen": right, "rejected": wrong, "source": "source_model_generated_pair", "review_status": "not_reviewed"},
           "method_readiness": {"prompt_skill": "candidate_task_only", "sft": "source_pair_needs_review",
                                "dpo": "source_model_generated_pair_needs_review", "nlft": "missing_candidate_correctness_feedback", "rl": "missing_reviewed_executable_reward"}}
    rows.append(row)
    return rows


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg["version"] != "v0.9" or cfg["seed"] != SEED:
        raise ValueError("Unexpected configuration")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    parent_dir = ROOT / cfg["parent"]
    manifest = json.loads((parent_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["artifacts_sha256"].items():
        if base.file_hash(parent_dir / name) != expected:
            raise ValueError(f"Parent artifact checksum mismatch: {name}")
    source_meta = base.load_source(ROOT, "halueval_mirror", [f"{x}/data-00000-of-00001.parquet" for x in cfg["configs"]])
    bad, parents, components = collections.Counter(), [], prev.Components()
    for task in cfg["configs"]:
        rel = f"{task}/data-00000-of-00001.parquet"
        for pos, obj in base.parquet_rows(ROOT / "data/raw/halueval_mirror" / rel):
            row = make_parent(source_meta, task, pos, obj, bad)
            if row:
                parents.append(row)
                components.add(row["group_keys"])
    for row in parents:
        component = components.find(row["group_keys"][0])
        bucket = rank("group:" + component) % 100
        row["candidate_split"] = "candidate_train" if bucket < 80 else "candidate_validation" if bucket < 90 else "final_test"
    print("SOURCE_PARENTS", len(parents), "COMPONENTS", len({components.find(k) for k in components.parent}), flush=True)

    old_test_exact, old_test_shingles, old_val_exact, old_val_shingles = set(), set(), set(), set()
    with (parent_dir / "final_test/requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            index(json.loads(line), old_test_exact, old_test_shingles)
    with (parent_dir / "master/candidate_validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            index(json.loads(line), old_val_exact, old_val_shingles)
    bad_components = set()
    for row in parents:
        split = row["candidate_split"]
        if overlaps(row, old_test_exact, old_test_shingles) or (split == "candidate_train" and overlaps(row, old_val_exact, old_val_shingles)):
            bad_components.add(components.find(row["group_keys"][0]))
    kept = []
    for row in parents:
        if components.find(row["group_keys"][0]) in bad_components:
            bad["new_source_existing_holdout_group_quarantine"] += 1
        else:
            kept.append(row)
    new_test_exact, new_test_shingles, new_val_exact, new_val_shingles = set(), set(), set(), set()
    for row in kept:
        if row["candidate_split"] == "final_test":
            index(row, new_test_exact, new_test_shingles)
        elif row["candidate_split"] == "candidate_validation":
            index(row, new_val_exact, new_val_shingles)
    print("PARENTS_AFTER_QUARANTINE", len(kept), flush=True)

    print("INDEX_INHERITED_GROUPS", flush=True)
    inherited_components, blocked_keys = prev.Components(), []
    for split in ("candidate_train", "candidate_validation"):
        with (parent_dir / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                inherited_components.add(row["group_keys"])
                if overlaps(row, new_test_exact, new_test_shingles) or (split == "candidate_train" and overlaps(row, new_val_exact, new_val_shingles)):
                    blocked_keys.append(row["group_keys"][0])
    blocked = {inherited_components.find(g) for g in blocked_keys}
    print("INHERITED_COMPONENTS_QUARANTINED", len(blocked), flush=True)

    stage = Path(tempfile.mkdtemp(prefix=".v0.9-staging-", dir=OUTPUT.parent))
    ids, group_splits, counts, samples = set(), {}, collections.Counter(), collections.defaultdict(list)
    try:
        for folder in ("master", "final_test", "views", "review"):
            (stage / folder).mkdir()
        streams = {key: (stage / rel).open("w", encoding="utf-8", newline="\n") for key, rel in {
            "candidate_train": "master/candidate_train.jsonl", "candidate_validation": "master/candidate_validation.jsonl",
            "requests": "final_test/requests.jsonl", "references": "final_test/references.jsonl",
            "preferences": "views/candidate_train_preference_preview.jsonl"}.items()}

        def remember(row, split):
            sid = row["sample_id"]
            if sid in ids:
                raise ValueError(f"Duplicate sample ID: {sid}")
            ids.add(sid)
            for group in row["group_keys"]:
                prior = group_splits.setdefault(group, split)
                if prior != split:
                    raise ValueError(f"Known group crossed splits: {group}")
            counts[(split, row["operation"], row["function_id"], row["language"], row["source"]["dataset_id"])] += 1

        def train_write(row):
            split = row["candidate_split"]
            remember(row, split)
            v08.write_jsonl(streams[split], row)
            if split == "candidate_train" and "preference" in row:
                v08.write_jsonl(streams["preferences"], {"sample_id": row["sample_id"], "source": row["source"],
                                 "group_keys": row["group_keys"], **row["preference"]})
            key = (row["operation"], row["function_id"], row["source"]["dataset_id"])
            bucket = samples[key]
            entry = (-rank("review:" + row["sample_id"]), row["sample_id"], row)
            if len(bucket) < 3:
                heapq.heappush(bucket, entry)
            elif entry[0] > bucket[0][0]:
                heapq.heapreplace(bucket, entry)

        print("WRITE_TEST", flush=True)
        with (parent_dir / "final_test/requests.jsonl").open(encoding="utf-8") as reqs, \
             (parent_dir / "final_test/references.jsonl").open(encoding="utf-8") as refs:
            for a, b in zip(reqs, refs, strict=True):
                request, reference = json.loads(a), json.loads(b)
                if request["sample_id"] != reference["sample_id"]:
                    raise ValueError("Parent test request/reference mismatch")
                remember({**reference, **request}, "final_test")
                streams["requests"].write(a)
                streams["references"].write(b)
        for item in kept:
            if item["candidate_split"] == "final_test":
                for row in derive(item, "test"):
                    remember(row, "final_test")
                    v08.write_jsonl(streams["requests"], prev.test_request(row))
                    v08.write_jsonl(streams["references"], prev.test_reference(row))
        print("WRITE_INHERITED", flush=True)
        for split in ("candidate_train", "candidate_validation"):
            with (parent_dir / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if inherited_components.find(row["group_keys"][0]) in blocked:
                        bad["inherited_group_quarantined_for_new_holdout"] += 1
                        continue
                    train_write(row)
        print("WRITE_RESPONSE_PAIRS", flush=True)
        for item in kept:
            if item["candidate_split"] in ("candidate_train", "candidate_validation"):
                for row in derive(item, item["candidate_split"]):
                    train_write(row)
        for stream in streams.values():
            stream.close()
        sample_rows = [x[2] for key in sorted(samples) for x in sorted(samples[key], key=lambda v: -v[0])]
        with (stage / "review/samples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in sample_rows:
                v08.write_jsonl(stream, {"sample_id": row["sample_id"], "operation": row["operation"], "function_id": row["function_id"],
                                        "source": row["source"], "input": row["input"], "reference": row["reference"],
                                        "review_status": "not_reviewed", "reviewer": None, "notes": None})
        flat = {"by_split_operation": {}, "by_split_function": {}, "by_split_language": {}, "by_split_source": {}}
        for (split, op, function, language, source), n in counts.items():
            for name, key in (("by_split_operation", f"{split}/{op}"), ("by_split_function", f"{split}/{function}"),
                              ("by_split_language", f"{split}/{language}"), ("by_split_source", f"{split}/{source}")):
                flat[name][key] = flat[name].get(key, 0) + n
        flat.update(rejected_or_reserved=dict(sorted(bad.items())), review_sample_count=len(sample_rows),
                    known_group_cross_split_count=0,
                    halueval_parent_counts=dict(collections.Counter(x["candidate_split"] + "/" + x["task"] for x in kept)))
        base.write_json(stage / "review/counts.json", flat)
        artifacts = {str(p.relative_to(stage)).replace(os.sep, "/"): base.file_hash(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        out = {"dataset_id": "functional_atoms", "version": "v0.9", "status": "frozen_project_partition_references_unreviewed",
               "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": SEED,
               "parent_dataset": cfg["parent"], "parent_manifest_sha256": base.file_hash(parent_dir / "manifest.json"),
               "generator_sha256": base.file_hash(Path(__file__)), "config_sha256": base.file_hash(CONFIG),
               "dependency_sha256": {"scripts/build_functional_atoms_review_v0_3.py": base.file_hash(Path(base.__file__)),
                                     "scripts/build_functional_atoms_v0_7.py": base.file_hash(Path(prev.__file__)),
                                     "scripts/build_functional_atoms_v0_8.py": base.file_hash(Path(v08.__file__))},
               "parent_manifest": manifest, "added_sources": {"halueval_mirror": source_meta}, "selection": cfg,
               "counts": flat, "artifacts_sha256": artifacts,
               "limits": manifest["limits"] + [
                   "HaluEval QA/dialogue source-designated responses were generated using models; labels, pair quality, rights and any supporting evidence need independent review.",
                   "HaluEval summary was excluded due to extensive overlap with the CNN/DailyMail public test corpus.",
                   "HaluEval groups were split by exact knowledge/request; pair variants inherit their parent split. Exact and sampled 13-word overlaps do not cover paraphrases or pretraining.",
                   "Do not mix v0.9 with any older train/validation or unclassified Aya pools; some inherited groups were quarantined for new holdouts."]}
        base.write_json(stage / "manifest.json", out)
        os.rename(stage, OUTPUT)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("OUTPUT", OUTPUT, "COUNTS", json.dumps(flat, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
