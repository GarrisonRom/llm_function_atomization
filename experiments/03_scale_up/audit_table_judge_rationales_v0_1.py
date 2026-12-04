#!/usr/bin/env python3
"""Check recognisable table-Judge rationale templates against source values."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = SOURCE / "table_rationale_diagnostic_v0_1"
METHODS = ("sft", "sft_skill", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl")
LINE = re.compile(r"^(s\d+)\|(supported|contradicted|insufficient_information)\|([A-F])\.([a-z_]+)\|(null|-?\d+)\|(.+)$", re.I)
CLAIM = re.compile(r"Candidate ([A-F]) has ([a-z_]+) equal to (-?\d+)\.")
REPORT = re.compile(r"^The table reports ([A-F])\.([a-z_]+) as (-?\d+); the claim states (-?\d+)\.?$", re.I)
MISSING = re.compile(r"^The table does not report ([A-F])\.([a-z_]+)\.?$", re.I)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    source = SOURCE / "data/judge_candidate_validation.jsonl"
    manifest = json.loads((SOURCE / "data/manifest.json").read_text(encoding="utf8"))
    if sha(source) != manifest["files"][source.name]["sha256"]:
        raise ValueError("Validation data hash mismatch")
    rows = {row["sample_id"]: row for row in (json.loads(line) for line in source.open(encoding="utf8"))
            if row["task_kind"] == "table_judge"}
    if not rows:
        raise ValueError("No table-Judge validation rows")
    all_details = []; summary = {}
    for method in METHODS:
        path = SOURCE / "evaluation/judge" / method / "predictions.jsonl"
        predictions = [json.loads(line) for line in path.open(encoding="utf8")]
        counts = collections.Counter(); seen = set()
        for prediction in predictions:
            if prediction["sample_id"] not in rows:
                continue
            row = rows[prediction["sample_id"]]
            if row["sample_id"] in seen:
                raise ValueError(f"Duplicate prediction: {method}/{row['sample_id']}")
            seen.add(row["sample_id"])
            lines = {}
            for line in prediction["final_output"].strip().splitlines():
                match = LINE.fullmatch(line.strip())
                if match:
                    item = match.group(1).lower()
                    if item in lines:
                        lines[item] = None
                    else:
                        lines[item] = match.groups()
            statements = {x["item_id"].lower(): x["text"] for x in row["context"]["statements"]}
            for expected in row["context"]["items"]:
                item_id = expected["item_id"].lower(); counts["items"] += 1
                fields = lines.get(item_id)
                evidence = expected["evidence"]
                claim = CLAIM.fullmatch(statements[item_id])
                if claim is None:
                    raise ValueError(f"Unexpected source claim: {row['sample_id']}/{item_id}")
                result = "unparseable_or_missing_line"; extracted = None; reason = None
                if fields:
                    _, label, candidate, field, observed, reason = fields
                    match = REPORT.fullmatch(reason.strip())
                    missing = MISSING.fullmatch(reason.strip())
                    if match:
                        got_candidate, got_field, got_actual, got_claim = match.groups()
                        extracted = {"candidate": got_candidate.upper(), "field": got_field.lower(),
                                     "reported_table_value": int(got_actual), "reported_claim_value": int(got_claim)}
                        correct = (got_candidate.upper() == evidence["candidate_id"] and
                                   got_field.lower() == evidence["field"].lower() and
                                   evidence["observed"] is not None and int(got_actual) == evidence["observed"] and
                                   int(got_claim) == int(claim.group(3)))
                        result = "template_consistent" if correct else "template_inconsistent"
                    elif missing:
                        got_candidate, got_field = missing.groups()
                        extracted = {"candidate": got_candidate.upper(), "field": got_field.lower(), "says_missing": True}
                        correct = (got_candidate.upper() == evidence["candidate_id"] and
                                   got_field.lower() == evidence["field"].lower() and evidence["observed"] is None)
                        result = "template_consistent" if correct else "template_inconsistent"
                    else:
                        result = "other_rationale_not_assessed"
                counts[result] += 1
                if prediction["score"].get("proxy_success"):
                    counts["proxy_pass_items"] += 1
                    counts["proxy_pass_" + result] += 1
                all_details.append({"method": method, "sample_id": row["sample_id"], "item_id": item_id,
                    "source_statement": statements[item_id], "source_evidence": evidence,
                    "rationale": reason, "extracted_rationale": extracted, "diagnosis": result,
                    "whole_response_proxy_pass": bool(prediction["score"].get("proxy_success"))})
        if seen != set(rows):
            raise ValueError(f"Prediction IDs incomplete: {method}")
        summary[method] = {"counts": dict(counts), "prediction_sha256": sha(path)}
    DEST.mkdir(parents=True)
    detail_path = DEST / "item_diagnostics.jsonl"
    with detail_path.open("x", encoding="utf8", newline="\n") as handle:
        for row in all_details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {"status": "complete", "split": "candidate_validation", "table_cases": len(rows),
              "source_sha256": sha(source), "script_sha256": sha(Path(__file__)), "methods": summary,
              "limitations": ["Only two exact English explanation templates are assessed; other text is not classified as wrong.",
                              "Matching a template and values does not establish general semantic correctness or human agreement.",
                              "Table claims and references are synthetic; results do not apply to natural-language evidence tasks.",
                              "This is a post-hoc development diagnostic and does not change the predeclared proxy score."]}
    with (DEST / "metrics.json").open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("TABLE_RATIONALE_DIAGNOSTIC", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
