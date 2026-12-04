#!/usr/bin/env python3
"""Compare recorded blind assistant judgments against automatic checks."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    audit = OUTPUT / "codex_blind_audit" / args.operation
    source = OUTPUT / "nlft_data" / args.operation / "examples.jsonl"
    queue = audit / "blind_queue.jsonl"
    marks = audit / "judgments_codex_v0_1.jsonl"
    manifest = json.loads((audit / "manifest.json").read_text(encoding="utf8"))
    if sha(source) != manifest["source_sha256"] or sha(queue) != manifest["queue_sha256"]:
        raise ValueError("Source or blind queue hash mismatch")
    entries = [json.loads(line) for line in queue.open(encoding="utf8")]
    reviews = [json.loads(line) for line in marks.open(encoding="utf8")]
    if [x["sample_id"] for x in entries] != [x["sample_id"] for x in reviews]:
        raise ValueError("Blind queue and judgments differ")
    sources = {row["sample_id"]: row for row in (json.loads(line) for line in source.open(encoding="utf8"))}
    differences = []
    for review in reviews:
        if review["verdict"] not in ("correct", "incorrect") or not review["evidence"].strip():
            raise ValueError("Every judgment requires a label and evidence")
        automatic = sources[review["sample_id"]]["correct"]
        if (review["verdict"] == "correct") != automatic:
            differences.append({"sample_id": review["sample_id"], "assistant_verdict": review["verdict"],
                                "checker_correct": automatic})
    result = {"status": "complete", "operation": args.operation, "count": len(reviews),
              "assistant_checker_agree": len(reviews) - len(differences), "differences": differences,
              "source_sha256": sha(source), "queue_sha256": sha(queue), "judgments_sha256": sha(marks),
              "limitations": ["Both checks can share mistakes and source data may contain ambiguous questions.",
                              "Assistant judgments are not human review or a substitute for larger reliability analysis."]}
    dest = audit / "comparison_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
