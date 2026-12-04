#!/usr/bin/env python3
"""Summarize review coverage and flag generic task-header quotations."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

from classify_answer_bags import atomic
from classify_span_mil import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/gradient_process_candidates/matched_natural_controls_20261123_v0_1"
REV = ROOT / "outputs/data_audits/matched_natural_controls_qwen8b_20261123_v0_1"
OUT = ROOT / "outputs/data_audits/matched_natural_controls_review_summary_20261123_v0_1"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()) if isinstance(text, str) else ""


def main():
    d = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    s = json.loads((REV / "status.json").read_text(encoding="utf-8"))
    if s["status"] != "complete" or digest(REV / "reviews.jsonl") != s["reviews_sha256"]:
        raise ValueError("complete review with matching hash required")
    if digest(DATA / "candidate_views.jsonl") != d["candidate_views_sha256"]:
        raise ValueError("candidate hash mismatch")
    data = {r["sample_id"]: r for r in read_jsonl(DATA / "candidate_views.jsonl")}
    reviews = read_jsonl(REV / "reviews.jsonl")
    if len(reviews) != len(data) or {r["sample_id"] for r in reviews} != set(data):
        raise ValueError("review and candidate IDs differ")
    OUT.mkdir(parents=True, exist_ok=False)
    counts, by_op, groups = Counter(), defaultdict(Counter), defaultdict(list)
    with (OUT / "per_view_checks.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for r in reviews:
            item = data[r["sample_id"]]; v = r["review"]
            task_body = item["prompt"].split("\n\n", 1)[1] if "\n\n" in item["prompt"] else ""
            task_quote = norm(v.get("task_quote"))
            in_body = len(task_quote) >= 5 and task_quote in norm(task_body)
            if v["parse_error"] is not None:
                verdict = "parse_error"
            elif r["output_truncated"]:
                verdict = "truncated"
            else:
                verdict = v["verdict"]
            flags = {"verdict": verdict, "task_quote_in_body": in_body,
                     "reference_quote_present": bool(v["reference_quote_present"]),
                     "quoted_body_and_reference": in_body and bool(v["reference_quote_present"]),
                     "reviewer_pass_with_both_quotes": verdict == "pass" and in_body and bool(v["reference_quote_present"])}
            outrow = {"sample_id": r["sample_id"], "context_group": r["context_group"],
                      "operation": r["operation"], "source_language_field": r["source_language_field"], **flags}
            f.write(json.dumps(outrow, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts["total"] += 1; counts["verdict/" + str(verdict)] += 1
            by_op[r["operation"]]["total"] += 1; by_op[r["operation"]]["verdict/" + str(verdict)] += 1
            for name in ("task_quote_in_body", "reference_quote_present", "quoted_body_and_reference", "reviewer_pass_with_both_quotes"):
                counts[name] += int(flags[name]); by_op[r["operation"]][name] += int(flags[name])
            groups[r["context_group"]].append(outrow)
    if any(len(g) != 4 or len({x["operation"] for x in g}) != 4 for g in groups.values()):
        raise ValueError("incomplete functional group")
    summary = {"status": "complete", "views": len(reviews), "groups": len(groups), "counts": dict(counts),
        "by_operation": {op: dict(c) for op,c in sorted(by_op.items())},
        "groups_where_all_four_reviewer_pass_with_both_quotes": sum(
            all(x["reviewer_pass_with_both_quotes"] for x in g) for g in groups.values()),
        "limitations": ["counts describe one fallible 8B reviewer, not semantic accuracy or data quality",
            "task body excludes only text before the first blank line and can still contain generic labels",
            "literal quote presence does not show semantic support", "groups and candidate sources remain under review",
            "no candidate was automatically approved for training"]}
    atomic(OUT / "summary.json", summary)
    atomic(OUT / "manifest.json", {"status": "complete", "review_sha256": digest(REV / "reviews.jsonl"),
        "candidate_sha256": digest(DATA / "candidate_views.jsonl"), "script_sha256": digest(Path(__file__)),
        "checks_sha256": digest(OUT / "per_view_checks.jsonl"), "summary_sha256": digest(OUT / "summary.json")})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
