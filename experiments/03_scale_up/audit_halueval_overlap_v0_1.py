#!/usr/bin/env python3
"""Diagnose a literal-passage-overlap shortcut on HaluEval development rows."""
import collections
import hashlib
import json
from pathlib import Path
import re

out = Path("outputs/experiments/scale_four_operations_v0_1")
source = out / "data/choose_candidate_validation.jsonl"
prediction = out / "evaluation/choose/sft/predictions.jsonl"
manifest = json.loads((out / "data/manifest.json").read_text(encoding="utf8"))
dest = out / "halueval_overlap_audit_v0_1.json"
if dest.exists():
    raise FileExistsError(dest)
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
if digest(source) != manifest["files"][source.name]["sha256"]:
    raise ValueError("Validation hash mismatch")
predictions = {row["sample_id"]: row for row in (json.loads(line) for line in prediction.open(encoding="utf8"))}
counts = collections.Counter()
for row in (json.loads(line) for line in source.open(encoding="utf8")):
    if row["stratum"] != "choose/halueval":
        continue
    counts["n"] += 1
    instruction = row["instruction"]
    if not instruction.startswith("Choose the best answer. Return only the candidate ID.\nMaterial: "):
        counts["unparseable"] += 1
        continue
    try:
        prefix, candidate_block = instruction.rsplit("\nCandidates:\n", 1)
        material = prefix.split("\nMaterial: ", 1)[1].rsplit("\nQuestion: ", 1)[0]
        ids = row["context"]["ids"]
        pattern = r"(?m)^(" + "|".join(re.escape(x) for x in ids) + r"): "
        markers = list(re.finditer(pattern, candidate_block))
        if [m.group(1) for m in markers] != ids:
            raise ValueError("Candidate markers not uniquely recoverable")
        candidates = {m.group(1): candidate_block[m.end():markers[i + 1].start() if i + 1 < len(markers) else len(candidate_block)].strip()
                      for i, m in enumerate(markers)}
    except (ValueError, IndexError):
        counts["unparseable"] += 1
        continue
    matches = [identifier for identifier in ids if candidates[identifier] and candidates[identifier] in material]
    counts["parseable"] += 1
    if len(matches) == 1:
        counts["unique_literal_match"] += 1
        counts["unique_literal_match_is_reference"] += matches[0] == row["context"]["answer"]
        counts["sft_correct_on_unique_literal_match"] += bool(predictions[row["sample_id"]]["score"]["proxy_success"])
    else:
        counts["no_or_multiple_literal_matches"] += 1
result = {"status": "complete", "split": "candidate_validation", "source_sha256": digest(source),
          "prediction_sha256": digest(prediction), "counts": dict(counts),
          "method": "Return the only candidate whose complete answer text appears literally inside the input material; abstain otherwise.",
          "limitations": ["This is a development diagnostic of the project conversion, not general semantic verification.",
                          "Source labels and literal matching can both be wrong; strings are matched case-sensitively.",
                          "The heuristic does not access references for its selection; references are used only for scoring.",
                          "No final-test outputs or labels were inspected."]}
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("HALUEVAL_OVERLAP_AUDIT", json.dumps(result["counts"]), flush=True)
