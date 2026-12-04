#!/usr/bin/env python3
"""Verify recorded metrics against predictions and summarize completed runs."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")
METHODS = ("sft", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl")
CONDITIONS = ("base", "base_skill", "sft", "sft_skill", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("candidate_validation", "final_test"), required=True)
    args = parser.parse_args()
    base = OUTPUT if args.split == "candidate_validation" else OUTPUT / "final_results"
    data = OUTPUT / ("data" if args.split == "candidate_validation" else "final_data")
    rows = {}; resources = {}; summaries = {}; baseline_ids = {}
    for op in OPS:
        ai_result = OUTPUT / "adapters" / op / "ai_rl/result.json"
        gate = OUTPUT / f"local_ai_reward_{op}/rl_gate.json"
        if args.split == "final_test":
            manifest = json.loads((OUTPUT / "final_data/manifest.json").read_text(encoding="utf8"))
            conditions = manifest["conditions_by_operation"][op]
        else:
            conditions = list(CONDITIONS) + (["ai_rl"] if ai_result.exists() else [])
            if not ai_result.exists() and not gate.exists():
                raise ValueError(f"AI gate outcome missing for {op}")
        data_name = f"{op}_{'candidate_validation' if args.split == 'candidate_validation' else 'final_test'}.jsonl"
        references = [json.loads(x) for x in (data / data_name).open(encoding="utf8")]
        ids = [x["sample_id"] for x in references]
        if len(ids) != len(set(ids)): raise ValueError(f"Duplicate IDs in {data_name}")
        baseline_ids[op] = ids
        rows[op] = {"n": len(ids), "strata": dict(collections.Counter(r["stratum"] for r in references)),
                    "languages": dict(collections.Counter(r["language"] for r in references))}
        summaries[op] = {}
        for condition in conditions:
            dest = base / "evaluation" / op / condition
            metrics = json.loads((dest / "metrics.json").read_text(encoding="utf8"))
            predictions = [json.loads(x) for x in (dest / "predictions.jsonl").open(encoding="utf8")]
            if [x["sample_id"] for x in predictions] != ids: raise ValueError(f"ID mismatch {op}/{condition}")
            if metrics["split"] != args.split or metrics["n"] != len(ids): raise ValueError(f"Split or count mismatch {op}/{condition}")
            overall = metrics["groups"]["overall"]
            if overall["proxy_success"] != sum(x["score"]["proxy_success"] for x in predictions): raise ValueError(f"Metric mismatch {op}/{condition}")
            summaries[op][condition] = {"n": len(ids), "proxy_success": overall["proxy_success"],
                "format_valid": overall["format_valid"], "model_generations": metrics["model_generations"],
                "input_tokens": metrics["input_tokens"], "output_tokens": metrics["output_tokens"],
                "generation_limit_count": metrics["generation_limit_count"], "groups": metrics["groups"]}
        resources[op] = {}
        methods = list(METHODS) + (["ai_rl"] if "ai_rl" in conditions else [])
        for method in methods:
            result = json.loads((OUTPUT / "adapters" / op / method / "result.json").read_text(encoding="utf8"))
            if result["status"] != "complete": raise ValueError(f"Incomplete {op}/{method}")
            resources[op][method] = result
        pair_sft, pair_dpo = resources[op]["pair_sft"], resources[op]["pair_dpo"]
        if (pair_sft["pair_data_sha256"] != pair_dpo["pair_data_sha256"] or pair_sft["optimizer_steps"] != pair_dpo["optimizer_steps"]):
            raise ValueError(f"Pair comparison mismatch for {op}")
        nlft, nlft_sft = resources[op]["nlft_auto"], resources[op]["nlft_matched_sft"]
        if (nlft["feedback_data_sha256"] != nlft_sft["feedback_data_sha256"] or nlft["optimizer_steps"] != nlft_sft["optimizer_steps"]):
            raise ValueError(f"NLFT comparison mismatch for {op}")
        rl, rl_sft = resources[op]["rule_rl"], resources[op]["rule_rl_sft"]
        if (rl["ordered_sample_ids_sha256"] != rl_sft["ordered_sample_ids_sha256"] or rl["optimizer_steps"] != rl_sft["optimizer_steps"]):
            raise ValueError(f"RL comparison mismatch for {op}")
        if "ai_rl" in resources[op]:
            ai = resources[op]["ai_rl"]
            if (ai["ordered_sample_ids_sha256"] != rl_sft["ordered_sample_ids_sha256"]
                    or ai["optimizer_steps"] != rl_sft["optimizer_steps"]):
                raise ValueError(f"AI RL comparison mismatch for {op}")
    summary = {"status": "complete", "split": args.split, "data": rows, "conditions": summaries, "training": resources,
               "limitations": ["Scores use candidate references or program rules, not independent human review.",
                               "Natural-language rationale correctness is not automatically validated.",
                               "Different methods consume different information and compute; report each contrast separately."]}
    dest = OUTPUT / f"summary_{args.split}_v0_2.json"
    if dest.exists(): raise FileExistsError(dest)
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_SUMMARY_COMPLETE", args.split, json.dumps({op: {c: f"{v['proxy_success']}/{v['n']}" for c, v in x.items()} for op, x in summaries.items()}), flush=True)


if __name__ == "__main__": main()
