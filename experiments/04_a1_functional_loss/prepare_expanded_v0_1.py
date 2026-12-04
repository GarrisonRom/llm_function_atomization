#!/usr/bin/env python3
"""Audit the broader dev set and the Skill checker's public-input boundary."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
sys.path.insert(0, str(ROOT / "experiments/03_scale_up"))
from build_data_v0_1 import sha
from expanded_common_v0_1 import load_development, read_cfg
from evaluate_expanded_v0_1 import public_skill_row
import eval_scale_v0_1 as project_eval


def main():
    cfg = read_cfg()
    dest = ROOT / cfg["output_dir"]
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    rows, _, metadata = load_development(cfg)
    checks = disagreements = 0
    for values in rows.values():
        for row in values:
            public = public_skill_row(row)
            for sample in ("", row["target"]):
                original = project_eval.skill_check(row, sample)
                restricted = project_eval.skill_check(public, sample)
                disagreements += int(original != restricted)
                checks += 1
    if disagreements:
        raise ValueError(f"Public Skill checker mismatch in {disagreements}/{checks} checks")
    audit = {"status": "complete", "data": metadata,
        "public_skill_checker": {"checks": checks, "disagreements": disagreements,
            "scope": "Original and restricted checker agree on empty and reference responses; public-only structural whitelist, no model run.",
            "limitations": ["Does not establish semantic correctness of generated explanations.",
                "Passing these two response forms does not prove equivalence for all possible model responses."]},
        "preparation_sha256": sha(Path(__file__)),
        "evaluator_sha256": sha(ROOT / "experiments/04_a1_functional_loss/evaluate_expanded_v0_1.py"),
        "common_sha256": sha(ROOT / "experiments/04_a1_functional_loss/expanded_common_v0_1.py"),
        "project_scorer_sha256": sha(ROOT / "experiments/03_scale_up/eval_scale_v0_1.py")}
    dest.mkdir(parents=True)
    (dest / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_EXPANDED_AUDIT", json.dumps({"rows": metadata["rows"],
        "groups": metadata["connected_source_groups_global"], "checks": checks,
        "known_train_group_overlap": metadata["known_group_overlap_with_pilot_train"]}), flush=True)


if __name__ == "__main__":
    main()
