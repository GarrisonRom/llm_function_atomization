#!/usr/bin/env python3
"""Audit actual AI critiques separately from candidate answers and gold labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
SOURCE = DIR / "nlft_examples_v0_1.jsonl"
CRITIQUES = DIR / "response_critiques_codex_v0_2.jsonl"
DEST = DIR / "nlft_examples_ai_critiques_v0_2.jsonl"
AUDIT = DIR / "nlft_feedback_audit_v0_2.json"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists() or AUDIT.exists():
        raise FileExistsError("New feedback version already exists")
    rows = read(SOURCE)
    critiques = read(CRITIQUES)
    by_key = {(x["case_id"], x["candidate"]): x["critique"] for x in critiques}
    wrong_keys = {(x["case_id"], x["candidate"]) for x in rows if not x["correct"]}
    if len(by_key) != len(critiques) or set(by_key) != wrong_keys:
        raise ValueError("Critiques do not match reviewed incorrect responses exactly")
    leakage = 0
    for row in rows:
        if not row["correct"] and row["standard_answer"].casefold() in row["judgment"].casefold():
            leakage += 1
    data = []
    for row in rows:
        entry = dict(row)
        entry["prior_pairwise_evidence"] = entry["judgment"]
        entry["judgment"] = None if row["correct"] else by_key[(row["case_id"], row["candidate"])]
        if entry["judgment"] and row["standard_answer"].casefold() in entry["judgment"].casefold():
            raise ValueError("Correct answer string appears in new critique")
        entry["feedback_origin"] = "Codex response-specific critique of the blinded training candidate"
        entry["human_review_status"] = "pending"
        data.append(entry)
    with DEST.open("x", encoding="utf8", newline="\n") as handle:
        for row in data:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {"examples": len(rows), "wrong_examples": len(wrong_keys), "manual_critiques": len(critiques),
             "v1_wrong_feedback_contains_exact_standard_answer": leakage,
             "v2_wrong_feedback_contains_exact_standard_answer": 0,
             "source_sha256": sha(SOURCE), "critiques_sha256": sha(CRITIQUES), "output_sha256": sha(DEST),
             "limitations": ["Exact-string check does not detect all indirect answer disclosure.",
                 "Critiques include table evidence and require independent human quality review.",
                 "The 27 items were already reviewed by Codex and checked against a rule verifier.",
                 "Only previously AI-reviewed records are exported; no unreviewed automatic critiques."]}
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("NLFT_FEEDBACK_AUDIT", json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
