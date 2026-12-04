#!/usr/bin/env python3
"""Supplement strict Judge metrics with tolerant per-item diagnostics."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/judge_relaxed_diagnostic_protocol_v0_1.json"
ITEM = re.compile(r"^s\d+$", re.I)
FIELD = re.compile(r"^([A-F])\.([a-z_]+)$", re.I)
LABELS = {"table_judge": {"supported", "contradicted", "insufficient_information"},
          "anli_judge": {"entailment", "contradiction", "neutral"},
          "scifact_judge": {"supported", "refuted"}}


def parse(text, kind):
    columns = 5 if kind == "table_judge" else 3
    rows = collections.defaultdict(list)
    for line in text.splitlines():
        line = line.strip().strip("|").strip()
        parts = [part.strip() for part in line.split("|", columns - 1)]
        if len(parts) != columns or not ITEM.fullmatch(parts[0]):
            continue
        rows[parts[0].lower()].append(parts[1:])
    return {item_id: values[0] for item_id, values in rows.items() if len(values) == 1}


def diagnostic(row, text):
    kind = row["task_kind"]
    parsed = parse(text, kind)
    counts = collections.Counter()
    details = []
    for expected in row["context"]["items"]:
        fields = parsed.get(expected["item_id"].lower())
        valid_label = bool(fields and fields[0].lower() in LABELS[kind])
        label_ok = valid_label and fields[0].lower() == expected["label"].lower()
        citation_ok = None; rationale_nonempty = None
        if kind == "table_judge":
            rationale_nonempty = bool(fields and fields[3].strip())
            if fields:
                match = FIELD.fullmatch(fields[1]); value = fields[2].lower()
                if match and re.fullmatch(r"null|-?\d+", value):
                    observed = None if value == "null" else int(value)
                    ref = expected["evidence"]
                    citation_ok = (match.group(1).upper() == ref["candidate_id"]
                                   and match.group(2).lower() == ref["field"].lower() and observed == ref["observed"])
                else:
                    citation_ok = False
        elif kind == "anli_judge":
            rationale_nonempty = bool(fields and fields[1].strip())
        elif fields:
            selected = {part.strip().lower() for part in fields[1].split(",")}
            allowed = [{(expected["material_id"] + "." + part).lower() for part in group}
                       for group in expected["evidence_sets"]]
            citation_ok = selected in allowed
        counts["items"] += 1
        counts["rows_parsed"] += bool(fields)
        counts["valid_labels"] += valid_label
        counts["labels_match_reference"] += label_ok
        if rationale_nonempty is not None:
            counts["rationale_items"] += 1
            counts["rationale_nonempty"] += rationale_nonempty
        if kind in ("table_judge", "scifact_judge"):
            counts["citation_items"] += 1
            counts["citations_match_reference"] += citation_ok is True
        details.append({"item_id": expected["item_id"], "row_parsed": bool(fields),
                        "valid_label": valid_label, "label_matches_reference": bool(label_ok),
                        "citation_matches_reference": citation_ok, "rationale_nonempty": rationale_nonempty})
    return dict(counts), details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    parser.add_argument("--conditions", nargs="+", required=True)
    args = parser.parse_args()
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    source = data / f"judge_{args.split}.jsonl"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != manifest["files"][source.name]["sha256"]:
        raise ValueError("Judge data hash mismatch")
    references = [json.loads(line) for line in source.open(encoding="utf8")]
    result_root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    for condition in args.conditions:
        path = result_root / "evaluation/judge" / condition / "predictions.jsonl"
        predictions = [json.loads(line) for line in path.open(encoding="utf8")]
        if [row["sample_id"] for row in predictions] != [row["sample_id"] for row in references]:
            raise ValueError(f"Sample IDs differ for {condition}")
        destination = OUTPUT / "judge_relaxed_diagnostic" / args.split / condition
        if destination.exists():
            raise FileExistsError(destination)
        totals = collections.defaultdict(collections.Counter); details = []
        for row, prediction in zip(references, predictions, strict=True):
            counts, per_item = diagnostic(row, prediction["final_output"])
            totals["overall"].update(counts); totals[row["stratum"]].update(counts)
            details.append({"sample_id": row["sample_id"], "stratum": row["stratum"], "items": per_item})
        destination.mkdir(parents=True)
        with (destination / "items.jsonl").open("x", encoding="utf8", newline="\n") as handle:
            for row in details:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        report = {"status": "complete", "split": args.split, "condition": condition, "n": len(references),
                  "groups": {k: dict(v) for k, v in sorted(totals.items())}, "data_sha256": digest,
                  "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                  "limitations": ["Labels and references are provisional; this is not human review.",
                                  "Rationale presence is not rationale correctness or evidence support.",
                                  "Markdown tolerance is diagnostic and does not change strict-contract results."]}
        (destination / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print("JUDGE_RELAXED_COMPLETE", condition, json.dumps(report["groups"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
