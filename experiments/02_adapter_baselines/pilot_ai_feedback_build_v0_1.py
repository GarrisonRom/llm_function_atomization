#!/usr/bin/env python3
"""Audit Codex's blind labels and export model-feedback training views.

The rule audit is independent of the labels and does not silently repair them.
No human approval is inferred. Only the candidate_train split is read.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
DEST = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
RESPONSE = re.compile(r"\s*(A|B|C|D|E|F|ABSTAIN)\s*\|\s*(eligible|none|unknown)\s*", re.I)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rule_decision(case):
    fields, limits = case["fields"], case["limits"]
    valid, unresolved = [], False
    for c in case["candidates"]:
        cost, minimum, maximum = c[fields["cost"]], c[fields["minimum"]], c[fields["maximum"]]
        checks = [None if cost is None else cost <= limits["maximum_cost"],
                  None if minimum is None else minimum >= limits["minimum_requirement"],
                  None if maximum is None else maximum <= limits["maximum_requirement"]]
        if False in checks:
            continue
        if None in checks:
            unresolved = True
        else:
            valid.append(c)
    if unresolved:
        return "ABSTAIN|unknown"
    if not valid:
        return "ABSTAIN|none"
    winner = min(valid, key=lambda x: (x[fields["cost"]], x["id"]))
    return f"{winner['id']}|eligible"


def canonical(text):
    m = RESPONSE.fullmatch(text)
    return f"{m.group(1).upper()}|{m.group(2).lower()}" if m else None


def main():
    train_path = PILOT / "data/choose_candidate_train.jsonl"
    blind_paths = [DEST / "blind_cases.jsonl", DEST / "blind_missing_cases.jsonl"]
    label_paths = [DEST / "judgments_codex_v0_1.jsonl", DEST / "judgments_missing_codex_v0_1.jsonl"]
    destinations = [DEST / "ai_preferences_v0_1.jsonl", DEST / "nlft_examples_v0_1.jsonl", DEST / "label_audit_v0_1.json"]
    if any(p.exists() for p in destinations):
        raise FileExistsError("Output already exists")
    rows = {x["sample_id"]: x for x in read_jsonl(train_path)}
    blind = [x for path in blind_paths for x in read_jsonl(path)]
    labels = [x for path in label_paths for x in read_jsonl(path)]
    by_id = {x["case_id"]: x for x in labels}
    if len(by_id) != len(labels) or len(blind) != len({x["case_id"] for x in blind}) or set(by_id) != {x["case_id"] for x in blind}:
        raise ValueError("Blind cases and labels do not match")
    issues, prefs, nlft, stats = [], [], [], collections.Counter()
    provenance = {"judge": "Codex assistant, LLM case-by-case assessment", "review_status": "not_human_reviewed",
                  "split": "candidate_train"}
    for case in blind:
        label = by_id[case["case_id"]]
        row = rows[case["sample_id"]]
        if row["instruction"] != case["instruction"]:
            issues.append({"case_id": case["case_id"], "issue": "instruction mismatch"})
            continue
        expected = rule_decision(row["context"]["case"])
        a_ok = canonical(case["candidate_a"]) == expected
        b_ok = canonical(case["candidate_b"]) == expected
        if (label["expected"], label["a_correct"], label["b_correct"]) != (expected, a_ok, b_ok):
            issues.append({"case_id": case["case_id"], "issue": "LLM/rule disagreement",
                           "llm": [label["expected"], label["a_correct"], label["b_correct"]],
                           "rule": [expected, a_ok, b_ok]})
            continue
        stats["cases_checked"] += 1
        if a_ok != b_ok:
            chosen = case["candidate_a"] if a_ok else case["candidate_b"]
            rejected = case["candidate_b"] if a_ok else case["candidate_a"]
            prefs.append({"case_id": case["case_id"], "sample_id": case["sample_id"],
                          "instruction": case["instruction"], "chosen": chosen, "rejected": rejected,
                          "evidence": label["evidence"], "preference_source": provenance})
            stats["strict_preference"] += 1
        elif a_ok:
            stats["both_correct_no_preference"] += 1
        else:
            stats["both_wrong_no_preference"] += 1
        for side, correct in (("a", a_ok), ("b", b_ok)):
            nlft.append({"case_id": case["case_id"], "sample_id": case["sample_id"], "candidate": side.upper(),
                         "instruction": case["instruction"], "output": case[f"candidate_{side}"],
                         "correct": correct, "standard_answer": label["expected"],
                         "judgment": None if correct else label["evidence"],
                         "judgment_source": provenance})
    audit = {"status": "passed" if not issues else "failed", "stats": dict(stats), "issues": issues,
             "sha256": {str(p.relative_to(ROOT)): digest(p) for p in [train_path, *blind_paths, *label_paths]},
             "limitations": ["Rule agreement is not independent human review.",
                             "Both AI judgment and rule can share a misunderstanding of the written contract.",
                             "This checks synthetic structured choices, not open-ended feedback quality."]}
    (DEST / "label_audit_v0_1.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    if issues:
        raise ValueError(f"Disagreement; inspect {DEST / 'label_audit_v0_1.json'}")
    for path, values in zip(destinations[:2], (prefs, nlft), strict=True):
        with path.open("x", encoding="utf8", newline="\n") as f:
            for item in values:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("AI_LABEL_AUDIT", json.dumps(audit), "nlft_examples", len(nlft))


if __name__ == "__main__":
    main()
