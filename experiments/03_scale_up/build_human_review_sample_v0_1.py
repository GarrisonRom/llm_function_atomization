#!/usr/bin/env python3
"""Create blinded, stratified human review queues from training candidates."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/human_review_sample_protocol_v0_1.json"
DEST = OUTPUT / "human_review_sample_v0_1"
OPS = ("produce", "judge", "choose", "change")


def rank(row):
    return hashlib.sha256(("human-review-v1|" + row["sample_id"]).encode()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    selected = {}
    for op in OPS:
        source = OUTPUT / "nlft_data" / op / "examples.jsonl"
        manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["examples_sha256"]:
            raise ValueError(f"Source hash mismatch: {op}")
        rows = sorted([json.loads(line) for line in source.open(encoding="utf8")], key=rank)
        choice = [row for correct in (False, True) for row in [x for x in rows if bool(x["correct"]) == correct][:25]]
        chosen_ids = {row["sample_id"] for row in choice}
        choice.extend(row for row in rows if row["sample_id"] not in chosen_ids and len(choice) < 50)
        choice.sort(key=rank)
        judgments_path = OUTPUT / f"local_ai_judge_{op}/judgments.jsonl"
        ai = {row["sample_id"]: row for row in (json.loads(line) for line in judgments_path.open(encoding="utf8"))}
        if len(ai) != len(rows) or set(ai) != {row["sample_id"] for row in rows}:
            raise ValueError(f"AI judgment IDs differ: {op}")
        selected[op] = (choice, ai, source, judgments_path)
    DEST.mkdir(parents=True)
    all_queue = []; all_key = []; counts = {}
    for op, (choice, ai, source, judgments_path) in selected.items():
        counts[op] = {"selected": len(choice), "program_correctness": dict(collections.Counter(str(row["correct"]) for row in choice)),
                      "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "ai_judgment_sha256": hashlib.sha256(judgments_path.read_bytes()).hexdigest()}
        for row in choice:
            all_queue.append({"sample_id": row["sample_id"], "operation": op, "task_kind": row["task_kind"],
                "instruction": row["instruction"], "candidate_response": row["output"],
                "reviewer": None, "review_date": None, "human_verdict": None,
                "human_evidence": None, "human_review_status": "pending"})
            judged = ai[row["sample_id"]]
            all_key.append({"sample_id": row["sample_id"], "operation": op, "standard_answer": row["standard_answer"],
                "program_correct": row["correct"], "program_feedback": row["judgment"],
                "local_ai_verdict": judged["ai_verdict"], "local_ai_explanation": judged["ai_explanation"],
                "local_ai_raw_output": judged["raw_judge_output"]})
    for name, rows in (("blind_queue.jsonl", all_queue), ("assistant_program_key.jsonl", all_key)):
        with (DEST / name).open("x", encoding="utf8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {"status": "complete", "counts": counts, "human_reviewed": 0,
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["Stratified queue, not a representative error-rate estimate.",
                              "All human review fields remain pending; AI labels are not human judgments."]}
    (DEST / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("HUMAN_REVIEW_SAMPLE_READY", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
