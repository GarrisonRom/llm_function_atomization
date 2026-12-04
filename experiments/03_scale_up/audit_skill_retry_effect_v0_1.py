#!/usr/bin/env python3
"""Pair first and final Skill outputs using the frozen development scorer."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_v0_1 as evaluation

SOURCE = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = SOURCE / "skill_retry_diagnostic_v0_1"
OPS = ("produce", "judge", "choose", "change")
METHODS = ("base_skill", "sft_skill")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads((SOURCE / "data/manifest.json").read_text(encoding="utf8"))
    details = []; result = {"status": "complete", "split": "candidate_validation", "operations": {},
        "script_sha256": sha(Path(__file__)),
        "limitations": ["Paired post-hoc diagnostic of retry within an existing Skill, not a general Skill architecture.",
                        "First and final answers both use Skill guidance; the checker decides when to retry.",
                        "The same frozen proxy scorer is used for both answers; it does not verify natural rationale semantics.",
                        "Public tests control code retry; hidden tests are used only in the existing score."]}
    for op in OPS:
        path = SOURCE / "data" / f"{op}_candidate_validation.jsonl"
        if sha(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Validation hash mismatch: {op}")
        rows = [json.loads(line) for line in path.open(encoding="utf8")]
        cases = {row["sample_id"]: row for row in rows}
        if len(cases) != len(rows):
            raise ValueError(f"Duplicate validation IDs: {op}")
        result["operations"][op] = {}
        for method in METHODS:
            predictions_path = SOURCE / "evaluation" / op / method / "predictions.jsonl"
            predictions = [json.loads(line) for line in predictions_path.open(encoding="utf8")]
            ids = [item["sample_id"] for item in predictions]
            if len(ids) != len(set(ids)) or set(ids) != set(cases):
                raise ValueError(f"Prediction IDs differ: {op}/{method}")
            counters = collections.defaultdict(collections.Counter)
            for prediction in predictions:
                row = cases[prediction["sample_id"]]
                first = evaluation.score(row, prediction["first_output"])
                final = evaluation.score(row, prediction["final_output"])
                if final != prediction["score"]:
                    raise ValueError(f"Original score mismatch: {op}/{method}/{row['sample_id']}")
                before, after = bool(first["proxy_success"]), bool(final["proxy_success"])
                transition = ("pass_to_pass" if before and after else "pass_to_fail" if before else
                              "fail_to_pass" if after else "fail_to_fail")
                for group in ("overall", "task/" + row["task_kind"], "language/" + row["language"], row["stratum"]):
                    count = counters[group]
                    count["n"] += 1; count["retry_used"] += bool(prediction["retry_used"])
                    count["first_pass"] += before; count["final_pass"] += after; count[transition] += 1
                details.append({"operation": op, "condition": method, "sample_id": row["sample_id"],
                    "task_kind": row["task_kind"], "language": row["language"],
                    "retry_used": prediction["retry_used"], "first_score": first, "final_score": final,
                    "transition": transition})
            result["operations"][op][method] = {"groups": {key: dict(value) for key, value in sorted(counters.items())},
                                                  "prediction_sha256": sha(predictions_path)}
    DEST.mkdir(parents=True)
    with (DEST / "paired_transitions.jsonl").open("x", encoding="utf8", newline="\n") as handle:
        for item in details:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (DEST / "metrics.json").open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("SKILL_RETRY_DIAGNOSTIC", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
