#!/usr/bin/env python3
"""Check choice-label and candidate-position baselines on development data."""
import collections
import hashlib
import json
from pathlib import Path

out = Path("outputs/experiments/scale_four_operations_v0_1")
data = out / "data"
manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
dest = out / "choice_position_audit_v0_1.json"
if dest.exists():
    raise FileExistsError(dest)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


splits = {}
for split in ("candidate_train", "candidate_validation"):
    source = data / f"choose_{split}.jsonl"
    if sha(source) != manifest["files"][source.name]["sha256"]:
        raise ValueError("Data hash mismatch")
    groups = collections.defaultdict(lambda: {"n": 0, "answer_ids": collections.Counter(),
                                               "answer_positions": collections.Counter()})
    for row in (json.loads(line) for line in source.open(encoding="utf8")):
        if row["task_kind"] != "mcq":
            continue
        group = groups[row["stratum"]]
        ids = row["context"]["ids"]
        answer = row["context"]["answer"]
        group["n"] += 1
        group["answer_ids"][answer] += 1
        group["answer_positions"][str(ids.index(answer) + 1)] += 1
    splits[split] = {key: {"n": value["n"], "answer_ids": dict(value["answer_ids"]),
                           "answer_positions_one_based": dict(value["answer_positions"]),
                           "always_first": value["answer_positions"]["1"],
                           "largest_answer_id_count_using_same_split": max(value["answer_ids"].values())}
                     for key, value in groups.items()}
result = {"status": "complete", "source_hashes": {split: sha(data / f"choose_{split}.jsonl") for split in splits},
          "groups": splits, "limitations": ["Largest ID count uses labels from the same split and is a descriptive upper-bound baseline, not a train-fitted predictor.",
                         "No final-test labels were opened; favorable or unfavorable position counts do not establish semantic task competence."]}
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("CHOICE_POSITION_AUDIT", json.dumps(result["groups"], ensure_ascii=False), flush=True)
