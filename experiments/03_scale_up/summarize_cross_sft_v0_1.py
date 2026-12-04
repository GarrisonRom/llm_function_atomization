#!/usr/bin/env python3
"""Summarize the within/cross-operation SFT evaluation matrix."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/full_sft_suite_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    base = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    matrix = {}
    for op in OPS:
        rows = [json.loads(line) for line in (data / f"{op}_{args.split}.jsonl").open(encoding="utf8")]
        ids = [row["sample_id"] for row in rows]
        matrix[op] = {}
        conditions = ["base", "mixed_sft"] + ["sft" if trained == op else f"cross_{trained}_sft" for trained in OPS]
        for condition in conditions:
            folder = base / "evaluation" / op / condition
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
            predictions = [json.loads(line) for line in (folder / "predictions.jsonl").open(encoding="utf8")]
            if [row["sample_id"] for row in predictions] != ids or metrics["split"] != args.split:
                raise ValueError(f"Mismatched prediction IDs or split: {op}/{condition}")
            success = sum(bool(row["score"]["proxy_success"]) for row in predictions)
            if success != metrics["groups"]["overall"]["proxy_success"]:
                raise ValueError("Metric mismatch")
            matrix[op][condition] = {"n": len(ids), "proxy_success": success,
                "format_valid": metrics["groups"]["overall"]["format_valid"],
                "input_tokens": metrics["input_tokens"], "output_tokens": metrics["output_tokens"],
                "wall_seconds_batched": metrics["wall_seconds_batched"], "groups": metrics["groups"]}
    report = {"status": "complete", "split": args.split, "matrix": matrix,
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["Single seed and unequal training sample counts; references are not independently human validated.",
                              "Differences may reflect output format or task familiarity, not only functional transfer.",
                              "Judge rationale semantics are not evaluated by the proxy scorer."]}
    destination = OUTPUT / f"cross_sft_matrix_{args.split}_v0_1.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("CROSS_SFT_MATRIX_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
