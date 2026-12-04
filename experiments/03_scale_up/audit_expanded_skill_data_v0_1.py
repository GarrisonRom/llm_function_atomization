#!/usr/bin/env python3
"""Audit every frozen expanded-Skill case and synthesized Judge preflight."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import build_expanded_skill_data_v0_1 as build
import eval_scale_composition_v0_1 as composition
import eval_scale_v0_1 as evaluation


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    dest = build.OUTPUT / "data/independent_audit_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    manifest = json.loads((build.OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
    source = build.OUTPUT / "data/choose_candidate_validation.jsonl"
    if sha(source) != manifest["files"][source.name]["sha256"] or manifest["protocol_sha256"] != sha(build.PROTOCOL):
        raise ValueError("Expanded validation source or protocol mismatch")
    existing = json.loads((build.LARGER / "data/manifest.json").read_text(encoding="utf8"))
    if sha(build.LARGER / "data/manifest.json") != manifest["larger_manifest_sha256"]:
        raise ValueError("Existing development manifest mismatch")
    protected = set()
    for operation in build.OPS:
        for split in ("candidate_train", "candidate_validation"):
            path = build.LARGER / "data" / f"{operation}_{split}.jsonl"
            if sha(path) != existing["files"][path.name]["sha256"]:
                raise ValueError("Existing development file hash mismatch")
            for line in path.open(encoding="utf8"):
                protected.update(json.loads(line)["group_keys"])
    dataset = json.loads((build.DATASET / "manifest.json").read_text(encoding="utf8"))
    test = build.DATASET / "final_test/references.jsonl"
    if sha(test) != dataset["test_artifacts_sha256"]["final_test/references.jsonl"]:
        raise ValueError("Final-test identifier file changed")
    for line in test.open(encoding="utf8"):
        protected.update(json.loads(line)["group_keys"])
    groups = set()
    ids = set()
    counts = {"cases": 0, "choice_reference_passes": 0, "judge_preflight_expected_passes": 0,
              "judge_preflight_flipped_label_rejected": 0}
    for line in source.open(encoding="utf8"):
        row = json.loads(line)
        keys = set(row["group_keys"])
        if row["sample_id"] in ids or groups.intersection(keys) or protected.intersection(keys):
            raise ValueError(f"Duplicate or protected case: {row['sample_id']}")
        ids.add(row["sample_id"])
        groups.update(keys)
        counts["cases"] += 1
        if not evaluation.skill_check(row, row["target"])[0] or not evaluation.score(row, row["target"])["proxy_success"]:
            raise ValueError(f"Choose reference fails checker: {row['sample_id']}")
        counts["choice_reference_passes"] += 1
        preflight = composition.make_preflight(row)
        if preflight is None:
            raise ValueError(f"Cannot create preflight: {row['sample_id']}")
        lines = []
        for item in preflight["context"]["items"]:
            ev = item["evidence"]
            value = "null" if ev["observed"] is None else str(ev["observed"])
            lines.append(f"{item['item_id']}|{item['label']}|{ev['candidate_id']}.{ev['field']}|{value}|Observed in the table.")
        expected = "\n".join(lines)
        if not evaluation.skill_check(preflight, expected)[0]:
            raise ValueError(f"Expected preflight fails checker: {row['sample_id']}")
        counts["judge_preflight_expected_passes"] += 1
        parts = lines[0].split("|")
        parts[1] = "contradicted" if parts[1] == "supported" else "supported"
        flipped = "\n".join(["|".join(parts), *lines[1:]])
        if evaluation.skill_check(preflight, flipped)[0]:
            raise ValueError(f"Flipped preflight label was accepted: {row['sample_id']}")
        counts["judge_preflight_flipped_label_rejected"] += 1
    if counts["cases"] != manifest["selected"]:
        raise ValueError("Selected case count mismatch")
    result = {"status": "complete", "passed": True, "counts": counts, "known_group_overlap": 0,
              "data_manifest_sha256": sha(build.OUTPUT / "data/manifest.json"), "source_sha256": sha(source),
              "script_sha256": sha(Path(__file__)),
              "limitations": ["Uses the same input-derived checker as the workflow, not independent human judgments.",
                              "Only group identifiers are used from parsed project final-test records.",
                              "Group checks cannot exclude unknown semantic duplicates or pretraining exposure."]}
    with dest.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("EXPANDED_SKILL_DATA_AUDIT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
