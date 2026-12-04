#!/usr/bin/env python3
"""Validate direct AI review provenance and quotations; never approve data."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/data_audits/matched_group_direct_ai_review_20261124_v1"
PACK = OUT / "review_pack.jsonl"
REVIEWS = OUT / "assistant_reviews.json"
PACK_MANIFEST = OUT / "manifest.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    before = {p.name: digest(p) for p in (PACK, REVIEWS, PACK_MANIFEST)}
    manifest = json.loads(PACK_MANIFEST.read_text(encoding="utf-8"))
    if before[PACK.name] != manifest["pack_sha256"]:
        raise ValueError("pack differs from pre-review manifest")
    pack = [json.loads(line) for line in PACK.read_text(encoding="utf-8").splitlines()]
    reviews = json.loads(REVIEWS.read_text(encoding="utf-8"))
    by_id = {row["sample_id"]: row for row in pack}
    if len(by_id) != len(pack) or len(reviews) != len(pack):
        raise ValueError("duplicate pack ID or missing review")
    reviewed, stats = set(), Counter()
    for review in reviews:
        sid = review["sample_id"]
        if sid in reviewed or sid not in by_id:
            raise ValueError("duplicate or unselected review ID")
        reviewed.add(sid)
        row = by_id[sid]
        if review["operation"] != row["operation"] or review["training_approval"] is not False:
            raise ValueError("operation mismatch or invalid approval")
        if not review["evidence"] or not review["limitations"]:
            raise ValueError("missing evidence or limitation")
        for item in review["evidence"]:
            if (not item.get("prompt_quote") or item["prompt_quote"] not in row["prompt"] or
                    not item.get("target_quote") or item["target_quote"] not in row["target"] or
                    not item.get("observation")):
                raise ValueError("unanchored quote or missing observation: " + sid)
            stats["anchored_evidence_items"] += 1
        stats["reviewed/" + review["operation"]] += 1
        stats["verdict/" + review["verdict"]] += 1
    if reviewed != set(by_id):
        raise ValueError("not every selected answer reviewed")
    after = {p.name: digest(p) for p in (PACK, REVIEWS, PACK_MANIFEST)}
    if before != after:
        raise ValueError("review input changed while validating")
    result = {"status": "direct_ai_reviews_recorded_no_training_approval",
        "created_utc": datetime.now(timezone.utc).isoformat(), "counts": dict(stats),
        "independent_group_count": len({r["context_group"] for r in pack}),
        "selected_answers": len(pack), "inputs_sha256": before, "script_sha256": digest(Path(__file__)),
        "limits": ["Quote matching proves string location, not the correctness of the judgment.",
            "Four deliberately stratified groups from one source are exploratory, not a population error-rate sample.",
            "The same assistant reviewed all examples; this is not independent human or multi-model ground truth.",
            "The source language field and rights remain unverified; none of the references are approved by this audit."]}
    path = OUT / "review_manifest.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
