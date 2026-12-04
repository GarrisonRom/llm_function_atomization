#!/usr/bin/env python3
"""Run input-derived deterministic programs on supported task contracts."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_v0_1 as evaluation

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/program_only_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def program(row):
    kind, ctx = row["task_kind"], row["context"]
    if kind == "table_choice":
        return "|".join(evaluation.infer_table(ctx["case"]))
    if kind == "redact":
        return ctx["original"].replace(ctx["old"], ctx["replacement"], 1)
    if kind == "table_judge":
        candidates = {candidate["id"]: candidate for candidate in ctx["case"]["candidates"]}
        lines = []
        for item in ctx["statements"]:
            match = evaluation.CLAIM.fullmatch(item["text"])
            if not match:
                raise ValueError("Statement does not match the supported input contract")
            cid, field, stated = match.groups(); value = candidates[cid][field]
            label = "insufficient_information" if value is None else "supported" if value == int(stated) else "contradicted"
            observed = "null" if value is None else str(value)
            explanation = ("The cited value is missing." if value is None else
                           f"The table gives {observed}; the statement claims {stated}.")
            lines.append(f"{item['item_id']}|{label}|{cid}.{field}|{observed}|{explanation}")
        return "\n".join(lines)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    destination = OUTPUT / "program_only" / args.split
    if destination.exists():
        raise FileExistsError(destination)
    results = {}; predictions = {}
    for op in OPS:
        source = data / f"{op}_{args.split}.jsonl"
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["files"][source.name]["sha256"]:
            raise ValueError(f"Data hash mismatch: {source}")
        rows = [json.loads(line) for line in source.open(encoding="utf8")]
        out = []; counts = collections.Counter()
        for row in rows:
            text = program(row)
            if text is None:
                continue
            score = evaluation.score(row, text)
            out.append({"sample_id": row["sample_id"], "task_kind": row["task_kind"], "stratum": row["stratum"],
                        "language": row["language"], "output": text, "score": score})
            counts["eligible"] += 1
            counts["format_valid"] += bool(score["format_valid"])
            counts["proxy_success"] += bool(score["proxy_success"])
        results[op] = {"all_view_samples": len(rows), **dict(counts), "model_generations": 0}
        predictions[op] = out
    destination.mkdir(parents=True)
    for op, records in predictions.items():
        with (destination / f"{op}_predictions.jsonl").open("x", encoding="utf8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    metrics = {"status": "complete", "split": args.split, "operations": results,
               "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "limitations": ["Uses only input-derived deterministic rules; only eligible synthetic contracts are scored.",
                               "Rationale nonemptiness is checked, but semantic adequacy is not automatically established.",
                               "Zero model calls does not imply zero program runtime or development cost."]}
    (destination / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("PROGRAM_ONLY_COMPLETE", args.split, json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
