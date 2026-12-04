#!/usr/bin/env python3
"""Preserve task roles in the 32-task review pilot; no AI scoring is performed."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from train_sft_baselines import atomic, digest

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("outputs/experiments/paper_pipeline_exploratory_20261123_v0_1")
MODES = ("raw_base", "shared", "expert", "shared_skill", "expert_skill")
INSTRUCTIONS = {
    "evaluate_one_candidate_response": "Evaluate the response using the conversation, explaining the assessment.",
    "compare_two_candidate_responses": "Compare the candidate responses and explain the choice.",
    "revise_response_using_original_feedback": "Revise the original response using the supplied feedback.",
}


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def package_task(row):
    """Apply the narrowly specified source/structure adapter; do not infer semantics."""
    family, data = row.get("task_family"), row.get("input")
    if row.get("source_dataset") != "nvidia/HelpSteer3" or family not in INSTRUCTIONS:
        return None, "unsupported_source_or_family"
    if not isinstance(data, dict) or data.get("instruction") != INSTRUCTIONS[family]:
        return None, "missing_or_unexpected_instruction"
    context = data.get("context")
    if not isinstance(context, list) or not context or not all(
        isinstance(turn, dict) and isinstance(turn.get("role"), str) and
        isinstance(turn.get("content"), str) for turn in context
    ):
        return None, "invalid_original_conversation"
    package = {"current_request": data["instruction"], "original_conversation": context}
    if family == "evaluate_one_candidate_response":
        if not nonempty_string(data.get("response")):
            return None, "invalid_response_to_evaluate"
        package["response_to_evaluate"] = data["response"]
    elif family == "compare_two_candidate_responses":
        options = data.get("candidates")
        if (not isinstance(options, list) or len(options) != 2 or not all(
            isinstance(option, dict) and nonempty_string(option.get("text")) and
            nonempty_string(option.get("source_label")) for option in options
        )):
            return None, "invalid_options_to_compare"
        package["options_to_compare"] = options
    elif family == "revise_response_using_original_feedback":
        feedback = data.get("feedback")
        if (not nonempty_string(data.get("original_response")) or not isinstance(feedback, list)
                or not feedback or not all(nonempty_string(item) for item in feedback)):
            return None, "invalid_original_response_or_feedback"
        package["original_response_to_revise"] = data["original_response"]
        package["feedback"] = feedback
    return package, None


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", default=str(BASE / "ai_review_structured_roles_development_v0_1"))
    args = parser.parse_args()
    gen = ROOT / BASE / "task_development_generation"
    data_file = ROOT / BASE / "data_manifest/task_development.jsonl"
    pilot_file = ROOT / BASE / "ai_review_v2_paired_calibration_v0_1/selection.json"
    selection = json.loads(pilot_file.read_text(encoding="utf-8"))
    gen_selection = json.loads((gen / "selection.json").read_text(encoding="utf-8"))
    result = json.loads((gen / "result.json").read_text(encoding="utf-8"))
    if (result.get("status") != "complete" or digest(gen / "selection.json") != result["selection_sha256"] or
            digest(data_file) != gen_selection["data_sha256"] or
            digest(gen / "result.json") != selection["generation_result_sha256"] or
            set(result["completed_modes"]) != set(MODES)):
        raise ValueError("frozen_input_hash_or_status_mismatch")
    ids = [item["sample_id"] for item in selection["selection"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_selected_sample")
    wanted = set(ids)
    source = {}
    with data_file.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["sample_id"] in wanted:
                if row["sample_id"] in source:
                    raise ValueError("duplicate_source_sample")
                source[row["sample_id"]] = row
    if set(source) != wanted:
        raise ValueError("selected_source_missing")
    generated = {}
    for mode in MODES:
        mode_file = gen / (mode + ".jsonl")
        if digest(mode_file) != result["files"][mode]:
            raise ValueError("generated_answer_hash_mismatch:" + mode)
        with mode_file.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["sample_id"] in wanted:
                    key = (row["sample_id"], mode)
                    if key in generated:
                        raise ValueError("duplicate_generated_answer")
                    generated[key] = row
    tasks, answers, private, rejected = [], [], [], []
    counts = Counter()
    for sid in ids:
        row = source[sid]
        task, error = package_task(row)
        if error:
            rejected.append({"sample_id": sid, "task_family": row.get("task_family"), "reason": error})
            continue
        task_id = sha_text("structured-task-v1|" + sid)
        tasks.append({"task_id": task_id, "current_task": task})
        counts[row["task_family"]] += 1
        for mode in MODES:
            key = (sid, mode)
            if key not in generated or not isinstance(generated[key].get("answer"), str):
                raise ValueError("missing_or_invalid_paired_answer:" + str(key))
            blind_id = sha_text("structured-answer-v1|" + sid + "|" + mode)
            answers.append({"blind_id": blind_id, "task_id": task_id,
                            "current_task": task, "answer_to_score": generated[key]["answer"]})
            private.append({"blind_id": blind_id, "task_id": task_id, "sample_id": sid, "mode": mode,
                            "material_group_id": row["material_group_id"],
                            "operation_metadata": row["operation"], "task_family": row["task_family"]})
    tasks.sort(key=lambda row: row["task_id"])
    answers.sort(key=lambda row: row["blind_id"])
    private.sort(key=lambda row: row["blind_id"])
    out = ROOT / args.output_directory
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "tasks.jsonl", tasks)
    write_jsonl(out / "blind_answers.jsonl", answers)
    write_jsonl(out / "private_mapping.jsonl", private)
    write_jsonl(out / "unsupported.jsonl", rejected)
    atomic(out / "manifest.json", {"status": "structured_inputs_prepared_not_scored",
        "pilot_input_tasks": len(ids), "structured_tasks": len(tasks), "blind_answers": len(answers),
        "unsupported_tasks": len(rejected), "counts_by_task_family": dict(counts),
        "generation_result_sha256": digest(gen / "result.json"), "data_sha256": digest(data_file),
        "pilot_selection_sha256": digest(pilot_file), "script_sha256": digest(Path(__file__)),
        "files": {name: digest(out / name) for name in
                  ("tasks.jsonl", "blind_answers.jsonl", "private_mapping.jsonl", "unsupported.jsonl")},
        "limitations": ["No AI scoring or task contract generated by this preparation.",
                        "Field validation does not prove task, label, feedback, or answer quality.",
                        "Only three exact HelpSteer3 task families are supported.",
                        "Hash IDs are pseudonyms and do not protect predictable sample IDs."]})
    print(json.dumps({"tasks": len(tasks), "blind_answers": len(answers),
                      "unsupported_tasks": len(rejected), "families": dict(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
