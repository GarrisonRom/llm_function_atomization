#!/usr/bin/env python3
"""Summarize guidance-only prompts and their paired Skill comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import summarize_paired_v0_1 as paired

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/prompt_parity_protocol_v0_1.json"
CONTRASTS = (("base_guidance_prompt", "base"), ("base_skill", "base_guidance_prompt"),
             ("base_guidance_prompt", "sft"), ("base_skill", "sft"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("candidate_validation", "final_test"))
    args = parser.parse_args()
    root = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    rng = np.random.default_rng(20261115)
    comparisons = {}
    for op in paired.OPS:
        comparisons[op] = {}
        for a, b in CONTRASTS:
            folders = [root / "evaluation" / op / method for method in (a, b)]
            left, right = [[json.loads(line) for line in (folder / "predictions.jsonl").open(encoding="utf8")]
                           for folder in folders]
            if [row["sample_id"] for row in left] != [row["sample_id"] for row in right]:
                raise ValueError(f"IDs differ: {op}/{a}/{b}")
            comparisons[op][a + "_minus_" + b] = paired.compare(
                [bool(row["score"]["proxy_success"]) for row in left],
                [bool(row["score"]["proxy_success"]) for row in right], rng, 10000)
            comparisons[op][a + "_minus_" + b]["inference_costs"] = {
                method: {k: value[k] for k in ("model_generations", "input_tokens", "output_tokens", "wall_seconds_batched")}
                for method, folder in zip((a, b), folders, strict=True)
                for value in [json.loads((folder / "metrics.json").read_text(encoding="utf8"))]}
        comparisons[op]["first_call_comparison"] = json.loads(
            (root / "evaluation" / op / "base_guidance_prompt/first_call_comparison.json").read_text(encoding="utf8"))
    report = {"status": "complete", "split": args.split, "comparisons": comparisons,
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["This is one guidance prompt, not an optimized prompt search.",
                              "Paired intervals resample cases rather than training runs; source labels are provisional.",
                              "The Skill has an extra checker and optional retry and incurs corresponding cost."]}
    dest = OUTPUT / f"prompt_parity_{args.split}_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("PROMPT_PARITY_SUMMARY_COMPLETE", args.split, flush=True)


if __name__ == "__main__":
    main()
