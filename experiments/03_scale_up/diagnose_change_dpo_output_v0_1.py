#!/usr/bin/env python3
"""Post-hoc diagnostics of a single DPO adapter on development outputs."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "experiments/03_scale_up"))
import eval_scale_v0_1 as evaluation

out = ROOT / "outputs/experiments/scale_four_operations_v0_1"
source = out / "data/change_candidate_validation.jsonl"
prediction = out / "evaluation/change/pair_dpo/predictions.jsonl"
manifest = json.loads((out / "data/manifest.json").read_text(encoding="utf8"))
dest = out / "change_dpo_output_diagnostic_v0_1.json"
if dest.exists():
    raise FileExistsError(dest)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
if sha(source) != manifest["files"][source.name]["sha256"]:
    raise ValueError("Validation source hash mismatch")
rows = {row["sample_id"]: row for row in (json.loads(line) for line in source.open(encoding="utf8"))}
counts = {"python": collections.Counter(), "redact": collections.Counter()}
for pred in (json.loads(line) for line in prediction.open(encoding="utf8")):
    row = rows[pred["sample_id"]]
    kind = row["task_kind"]
    result = counts[kind]
    result["n"] += 1
    result["strict_success"] += bool(pred["score"]["proxy_success"])
    text = pred["final_output"]
    if kind == "python":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.I | re.S)
        result["contains_single_fenced_code_block"] += len(blocks) == 1
        if len(blocks) == 1:
            public = evaluation.check_code(blocks[0], row["context"]["public_tests"])
            hidden = evaluation.check_code(blocks[0], row["context"]["hidden_tests"])
            result["single_fenced_block_passes_both_test_sets"] += public and hidden
    else:
        expected = row["context"]["original"].replace(row["context"]["old"], row["context"]["replacement"], 1)
        result["equals_replacement_only"] += text == row["context"]["replacement"]
        result["proper_nonempty_substring_of_expected"] += bool(text) and text != expected and text in expected
result = {"status": "complete", "operation": "change", "method": "pair_dpo", "split": "candidate_validation",
          "source_sha256": sha(source), "prediction_sha256": sha(prediction),
          "groups": {key: dict(value) for key, value in counts.items()},
          "limitations": ["Post-hoc diagnostics only; the predeclared strict scores are unchanged.",
                          "Code checks only a small AST whitelist and finite input/output tests.",
                          "Single adapter, one seed and one DPO configuration cannot characterize DPO generally.",
                          "No final-test outputs or labels were inspected."]}
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("CHANGE_DPO_DIAGNOSTIC", json.dumps(result["groups"]), flush=True)
