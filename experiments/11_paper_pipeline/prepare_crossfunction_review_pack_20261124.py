#!/usr/bin/env python3
"""Select whole same-conversation candidate groups for direct AI review.

This creates a review-only pack. It does not approve data or freeze a test set.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/gradient_process_candidates/matched_natural_controls_20261123_v0_1"
SOURCE = DATA / "candidate_views.jsonl"
MANIFEST = DATA / "manifest.json"
PRIOR = [ROOT / "outputs/data_audits" / name for name in (
    "matched_controls_assistant_review_20261124_v1/assistant_review.jsonl",
    "matched_controls_assistant_review_20261124_v2/assistant_review.jsonl",
    "matched_controls_assistant_review_20261124_v3/assistant_review.jsonl",
    "matched_natural_controls_prompt_id_calibration_direct_review_20261124_v1/review.jsonl",
)]
OUT = ROOT / "outputs/data_audits/matched_group_direct_ai_review_20261124_v1"
SEED = "whole-group-direct-ai-review-20261124-v1"
OPS = ("produce", "judge", "choose", "change")
PER_LANGUAGE = {"english": 2, "chinese": 2}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
              for p in [SOURCE, MANIFEST, *PRIOR]}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if digest(SOURCE) != manifest["candidate_views_sha256"]:
        raise ValueError("candidate file differs from recorded source hash")
    prior_ids = set()
    for path in PRIOR:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                prior_ids.add(json.loads(line)["sample_id"])
    groups = defaultdict(dict)
    seen = set()
    with SOURCE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sid, group, operation = row["sample_id"], row["context_group"], row["operation"]
            if sid in seen or operation in groups[group]:
                raise ValueError("duplicate sample or operation in material group")
            seen.add(sid)
            groups[group][operation] = row
    prior_groups = {g for g, rows in groups.items() if any(r["sample_id"] in prior_ids for r in rows.values())}
    choices, eligible_counts = [], {}
    for language, count in PER_LANGUAGE.items():
        eligible = []
        for group, rows in groups.items():
            if group in prior_groups or set(rows) != set(OPS):
                continue
            if {r.get("source_language_field") for r in rows.values()} != {language}:
                continue
            rank = hashlib.sha256((SEED + "|" + group).encode("utf-8")).hexdigest()
            eligible.append((rank, group))
        eligible.sort()
        eligible_counts[language] = len(eligible)
        if len(eligible) < count:
            raise ValueError("not enough eligible groups: " + language)
        choices.extend((language, rank, group) for rank, group in eligible[:count])
    OUT.mkdir(parents=True, exist_ok=False)
    pack = OUT / "review_pack.jsonl"
    with pack.open("x", encoding="utf-8", newline="\n") as output:
        for language, rank, group in choices:
            for operation in OPS:
                row = groups[group][operation]
                keep = {k: row.get(k) for k in ("sample_id", "context_group", "operation", "partition",
                    "source", "source_dataset", "source_language_field", "task_family", "target_provenance",
                    "selection_flags", "prompt", "target")}
                keep.update({"selection_rank_sha256": rank, "review_status": "pending_direct_ai_review",
                             "training_approval": False})
                output.write(json.dumps(keep, ensure_ascii=False, separators=(",", ":")) + "\n")
    after = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
             for p in [SOURCE, MANIFEST, *PRIOR]}
    if before != after:
        raise RuntimeError("source changed while preparing pack")
    result = {"status": "review_pack_only_not_approved", "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "groups_by_source_language_field": PER_LANGUAGE,
        "eligible_groups_by_source_language_field": eligible_counts,
        "excluded_groups_with_any_prior_direct_review": len(prior_groups),
        "groups": [{"language_field": lang, "rank_sha256": rank, "context_group": group}
                   for lang, rank, group in choices],
        "answers": len(choices) * len(OPS), "inputs_sha256": before,
        "pack_sha256": digest(pack), "script_sha256": digest(Path(__file__)),
        "limits": ["Language metadata is unverified; selection is stratified, not representative of all data.",
                   "Same conversation may use different evaluated or edited candidate answers across functions.",
                   "The review pack is exploratory and is neither a final independent test nor an approved training set.",
                   "AI reviewer and same-source upstream labels are not independent human ground truth."]}
    (OUT / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
