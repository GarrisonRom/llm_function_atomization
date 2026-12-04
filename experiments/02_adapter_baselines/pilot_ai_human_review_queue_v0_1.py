#!/usr/bin/env python3
"""Export the AI-adjudicated training cases for a later independent human review."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"


def read(path): return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    out = DEST / "human_review_queue_v0_1.jsonl"
    key = DEST / "human_review_ai_key_v0_1.jsonl"
    if out.exists() or key.exists(): raise FileExistsError("Human review output exists")
    cases = read(DEST / "blind_cases.jsonl") + read(DEST / "blind_missing_cases.jsonl")
    labels = {x["case_id"]: x for x in read(DEST / "judgments_codex_v0_1.jsonl") + read(DEST / "judgments_missing_codex_v0_1.jsonl")}
    with out.open("x", encoding="utf8", newline="\n") as f, key.open("x", encoding="utf8", newline="\n") as answer_key:
        for case in cases:
            row = {**case, "review_status": "pending", "human_a_correct": None, "human_b_correct": None,
                   "human_preference": None, "human_evidence": None, "human_reviewer": None}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            answer_key.write(json.dumps(labels[case["case_id"]], ensure_ascii=False) + "\n")
    print("HUMAN_REVIEW_QUEUE", len(cases), out)


if __name__ == "__main__": main()
