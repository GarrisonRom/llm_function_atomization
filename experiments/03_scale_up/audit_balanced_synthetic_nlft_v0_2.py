#!/usr/bin/env python3
"""Audit synthetic feedback pairs and capture implementation provenance."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_v0_1 as evaluation

OUT = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
SOURCE = ROOT / "outputs/experiments/scale_four_operations_v0_2"
destination = OUT / "independent_audit_v0_2.json"
if destination.exists():
    raise FileExistsError(destination)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contains_answer(text, answer):
    # A one-character candidate ID is not leaked merely because the same
    # letter appears inside ordinary English words. Check standalone IDs.
    if len(answer) <= 2 and answer.isalnum():
        return bool(re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text, flags=re.IGNORECASE))
    return answer.casefold() in text.casefold()


manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf8"))
sources = json.loads((SOURCE / "pair_data/manifest.json").read_text(encoding="utf8"))
results = {}
for op in ("produce", "judge", "choose", "change"):
    origin = SOURCE / "pair_data" / f"{op}_train.jsonl"
    data = OUT / "nlft_data" / op / "examples.jsonl"
    if sha(origin) != sources["files"][origin.name]["sha256"] or sha(data) != manifest["operations"][op]["examples_sha256"]:
        raise ValueError(f"Data hash mismatch for {op}")
    originals = {row["sample_id"]: row for row in (json.loads(line) for line in origin.open(encoding="utf8"))}
    grouped = collections.defaultdict(dict)
    for row in (json.loads(line) for line in data.open(encoding="utf8")):
        if row["candidate"] in grouped[row["case_id"]]:
            raise ValueError(f"Duplicate candidate: {row['sample_id']}")
        grouped[row["case_id"]][row["candidate"]] = row
    if len(grouped) != 1024:
        raise ValueError(f"Incorrect independent case count for {op}")
    kinds = collections.Counter()
    for case_id, pair in grouped.items():
        if set(pair) != {"reference", "synthetic_negative"} or case_id not in originals:
            raise ValueError(f"Broken source or pair linkage: {case_id}")
        original = originals[case_id]
        positive, negative = pair["reference"], pair["synthetic_negative"]
        if (positive["output"] != original["target"] or negative["output"] != original["rejected"] or
                positive["standard_answer"] != original["target"] or negative["standard_answer"] != original["target"] or
                positive["instruction"] != original["instruction"] or negative["instruction"] != original["instruction"] or
                not positive["correct"] or negative["correct"] or positive["judgment"] is not None or not negative["judgment"]):
            raise ValueError(f"Incorrect candidate content or feedback metadata: {case_id}")
        if (not evaluation.score(original, positive["output"])["proxy_success"] or
                evaluation.score(original, negative["output"])["proxy_success"]):
            raise ValueError(f"Checker disagreement: {case_id}")
        if contains_answer(negative["judgment"], positive["output"]):
            raise ValueError(f"Exact target string appears in negative feedback: {case_id}")
        kinds[original["task_kind"]] += 1
    validation = OUT / "data" / f"{op}_candidate_validation.jsonl"
    source_validation = SOURCE / "data" / validation.name
    if sha(validation) != sha(source_validation):
        raise ValueError(f"Validation view changed: {op}")
    results[op] = {"cases": len(grouped), "responses": 2 * len(grouped),
                   "rule_passing_references": len(grouped), "rule_failing_negatives": len(grouped),
                   "cases_by_task_kind": dict(kinds), "validation_sha256": sha(validation)}
    print("BALANCED_INDEPENDENT_AUDIT", op, json.dumps(results[op]), flush=True)

paths = ["configs/training/scale_four_operations_v0_2.json",
         "experiments/03_scale_up/balanced_synthetic_nlft_protocol_v0_1.json",
         "experiments/03_scale_up/build_balanced_synthetic_nlft_v0_1.py",
         "experiments/03_scale_up/build_scale_nlft_feedback_v0_1.py",
         "experiments/03_scale_up/eval_scale_v0_1.py",
         "experiments/03_scale_up/train_balanced_synthetic_nlft_v0_1.py",
         "experiments/03_scale_up/eval_balanced_synthetic_nlft_v0_1.py",
         "experiments/02_adapter_baselines/pilot_nlft_train_v0_2.py",
         "experiments/02_adapter_baselines/pilot_train_v0_1.py",
         "scripts/safe_code_verifier_v0_10.py"]
report = {"status": "complete", "operations": results,
          "implementation_sha256": {path: sha(ROOT / path) for path in paths},
          "limitations": ["Audit uses the same finite automatic checker, not independent semantic or human judgment.",
                          "Short candidate IDs are checked as standalone tokens; these checks cannot exclude indirect answer leakage.",
                          "No final-test references or outputs were opened."]}
destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("BALANCED_INDEPENDENT_AUDIT_COMPLETE", destination, flush=True)
