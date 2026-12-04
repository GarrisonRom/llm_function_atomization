#!/usr/bin/env python3
"""Compare locked assistant review with source labels, without overwriting it."""
import collections
import hashlib
import json
from pathlib import Path

root = Path.cwd() / "outputs/experiments/scale_four_operations_v0_1"
audit = root / "codex_blind_audit/judge_anli_dev_sft_v0_1"
findings_path = audit / "codex_findings.json"
queue_path = audit / "blind_queue.jsonl"
source = root / "data/judge_candidate_validation.jsonl"
predictions = root / "evaluation/judge/sft/predictions.jsonl"
destination = audit / "reference_comparison.json"
if destination.exists():
    raise FileExistsError(destination)
findings = json.loads(findings_path.read_text(encoding="utf8"))
queue = {row["sample_id"]: row for row in (json.loads(line) for line in queue_path.open(encoding="utf8"))}
records = {row["sample_id"]: row for row in (json.loads(line) for line in source.open(encoding="utf8"))
           if row["sample_id"] in queue}
scores = {row["sample_id"]: row["score"] for row in (json.loads(line) for line in predictions.open(encoding="utf8"))
          if row["sample_id"] in queue}
if set(records) != set(queue) or set(scores) != set(queue):
    raise ValueError("Missing source or prediction for selected sample")
counts = collections.Counter()
comparisons = []
for reviewed in findings["records"]:
    sample_id = reviewed["sample_id"]
    expected = {item["item_id"]: item["label"].lower() for item in records[sample_id]["context"]["items"]}
    for item in reviewed["items"]:
        source_label = expected[item["item_id"]]
        match = item["proposed_label"].lower() == source_label
        counts["items"] += 1
        counts["model_label_matches_source"] += match
        counts["model_label_matches_source_but_rationale_not_plausible"] += match and item["rationale_assessment"] != "plausible"
        counts["rationale_" + item["rationale_assessment"]] += 1
        comparisons.append({"sample_id": sample_id, "item_id": item["item_id"],
                            "source_label": source_label, "model_label": item["proposed_label"],
                            "model_label_matches_source": match,
                            "assistant_label_assessment": item["assessment"],
                            "assistant_rationale_assessment": item["rationale_assessment"],
                            "assistant_evidence": item["evidence"]})
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
result = {"status": "complete", "queue_sha256": digest(queue_path), "findings_sha256": digest(findings_path),
          "source_sha256": digest(source), "prediction_sha256": digest(predictions),
          "counts": dict(counts), "items": comparisons,
          "limitations": ["Source labels and assistant assessments are not independently adjudicated.",
                          "Rationale assessments include partial answers, not only factual errors.",
                          "The sample is small and comes from the development set."]}
destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("RATIONALE_AUDIT_SUMMARY", json.dumps(result["counts"], ensure_ascii=False), flush=True)
for item in comparisons:
    if item["model_label_matches_source"] and item["assistant_rationale_assessment"] in (
        "contradicts_material", "conflicts_with_label", "unsupported"):
        print("EXAMPLE", json.dumps(item, ensure_ascii=False), flush=True)
