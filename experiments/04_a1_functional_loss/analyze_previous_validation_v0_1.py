#!/usr/bin/env python3
"""Context only: compare prior per-function SFT and Skill on their existing dev outputs."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from expanded_common_v0_1 import CONFIG, load_development, read_cfg
from expanded_statistics_v0_1 import paired, rate


def main():
    cfg = read_cfg()
    rows, group_by_sample, metadata = load_development(cfg)
    output = ROOT / cfg["output_dir"]
    audit = json.loads((output / "data_audit.json").read_text(encoding="utf8"))
    if audit.get("status") != "complete" or audit.get("data") != metadata:
        raise ValueError("Development source audit mismatch")
    dest = output / "previous_validation_comparison_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    eval_root = ROOT / "outputs/experiments/scale_four_operations_v0_1/evaluation"
    rates, comparisons, strata, sources = {}, {}, {}, {}
    methods = ("base", "base_skill", "sft", "sft_skill")
    for op in cfg["operations"]:
        expected_ids = {r["sample_id"] for r in rows[op]}
        predictors = {}
        metrics_headers = set()
        for method in methods:
            folder = eval_root / op / method
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
            if (metrics.get("status") != "complete" or metrics.get("split") != "candidate_validation"
                    or metrics.get("condition") != method or metrics.get("operation") != op):
                raise ValueError(f"Invalid prior metrics: {op}/{method}")
            metrics_headers.add((metrics["scorer_sha256"], metrics["config_sha256"], metrics["max_new_tokens"]))
            records = []
            with (folder / "predictions.jsonl").open(encoding="utf8") as handle:
                for line in handle:
                    row = json.loads(line)
                    row["source_group_component"] = group_by_sample[(op, row["sample_id"])]
                    row["proxy"] = row["score"]
                    records.append(row)
            if len(records) != len(expected_ids) or {r["sample_id"] for r in records} != expected_ids:
                raise ValueError(f"Prior predictions do not match dev IDs: {op}/{method}")
            predictors[method] = records
            rates[f"{op}/{method}"] = rate(records, cfg["bootstrap_seed"], f"previous|{op}|{method}", cfg["bootstrap_replicates"])
            sources[f"{op}/{method}"] = {"metrics_sha256": sha(folder / "metrics.json"),
                "predictions_sha256": sha(folder / "predictions.jsonl"), "model_generations": metrics["model_generations"],
                "generation_limit_count": metrics["generation_limit_count"], "retry_count": metrics["retry_count"]}
        if len(metrics_headers) != 1:
            raise ValueError(f"Prior methods use different scoring/configuration: {op}")
        for left, right in (("base", "sft"), ("base", "base_skill"), ("sft", "sft_skill")):
            comparisons[f"{op}/{left}_to_{right}"] = paired(predictors[left], predictors[right], cfg["bootstrap_seed"],
                f"previous|{op}|{left}|{right}", cfg["bootstrap_replicates"])
        for method, records in predictors.items():
            grouped = collections.defaultdict(list)
            for record in records:
                grouped[record["stratum"]].append(record)
            for stratum, subset in sorted(grouped.items()):
                strata[f"{method}/{stratum}"] = rate(subset, cfg["bootstrap_seed"],
                    f"previous|stratum|{method}|{stratum}", cfg["bootstrap_replicates"])
    result = {"status": "complete", "comparison": "Previously completed per-function SFT/Skill experiments; contains no A1 output",
        "source_split": "candidate_validation", "data": metadata, "methods": list(methods),
        "rates": rates, "paired_comparisons": comparisons, "strata": strata, "source_results": sources,
        "bootstrap": {"replicates": cfg["bootstrap_replicates"], "seed": cfg["bootstrap_seed"],
            "unit": "connected component of known source group keys; resampled with replacement",
            "interval": "percentile 95%, omitted for fewer than 30 groups"},
        "limitations": cfg["limitations"] + ["Earlier SFT uses separate per-operation adapters with a different training dataset and settings from A1.",
            "A1 has not yet been evaluated on these rows; prior results do not estimate its effect.",
            "Output-format strictness and source-reference limitations can dominate proxy scores.",
            "Differences and intervals are exploratory with no multiple-comparison correction; they are not final significance claims."],
        "analysis_sha256": sha(Path(__file__)), "statistics_sha256": sha(ROOT / "experiments/04_a1_functional_loss/expanded_statistics_v0_1.py"),
        "config_sha256": sha(CONFIG), "data_audit_sha256": sha(output / "data_audit.json")}
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_PREVIOUS_CONTEXT_COMPLETE", json.dumps({"rows": metadata["rows"], "comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    main()
