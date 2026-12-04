#!/usr/bin/env python3
"""Summarize paired model comparisons and preserve inspectable response samples."""
from __future__ import annotations

import collections
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from expanded_statistics_v0_1 import paired
from scaled_common_v0_1 import CONFIG, config


def records(path, cfg, normalize_old=False):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf8"))
    predictions = path / "predictions.jsonl"
    if (metrics.get("status") != "complete" or metrics.get("predictions_sha256") != sha(predictions)
            or (not normalize_old and metrics.get("config_sha256") != sha(CONFIG))):
        raise ValueError(f"Missing or mismatched evaluation: {path}")
    if normalize_old:
        expanded_config = ROOT / cfg["expanded_config"]
        expanded_cfg = json.loads(expanded_config.read_text(encoding="utf8"))
        audit = ROOT / expanded_cfg["output_dir"] / "data_audit.json"
        if (metrics.get("config_sha256") != sha(expanded_config)
                or metrics.get("data_audit_sha256") != sha(audit)
                or metrics.get("evaluator_sha256") != sha(ROOT / "experiments/04_a1_functional_loss/evaluate_expanded_v0_1.py")):
            raise ValueError("Reused broad baseline has a different protocol")
    with predictions.open(encoding="utf8") as stream:
        data = [json.loads(line) for line in stream]
    if len(data) != metrics["rows"]:
        raise ValueError(f"Prediction count mismatch: {path}")
    if normalize_old:
        for row in data:
            row["sample_id"] = row["operation"] + "\u001f" + row["sample_id"]
    if len({x["sample_id"] for x in data}) != len(data):
        raise ValueError(f"Duplicate prediction ID: {path}")
    return data, metrics


def macro_effect(left, right, operations, seed, replicates):
    a = {r["sample_id"]: r for r in left}
    b = {r["sample_id"]: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError("Macro comparison contains mismatched identities")
    grouped = collections.defaultdict(lambda: [[0, 0] for _ in operations])
    for item in a:
        x, y = a[item], b[item]
        if (x["operation"] != y["operation"] or
                x["source_group_component"] != y["source_group_component"]):
            raise ValueError("Macro comparison contains mismatched groups or operations")
        index = operations.index(x["operation"])
        group = grouped[x["source_group_component"]][index]
        group[0] += 1
        group[1] += int(bool(y["proxy"]["proxy_success"])) - int(bool(x["proxy"]["proxy_success"]))
    groups = [grouped[key] for key in sorted(grouped)]
    counts = [sum(group[i][0] for group in groups) for i in range(len(operations))]
    if any(n == 0 for n in counts):
        raise ValueError("Macro comparison is missing a function")
    effect = sum(sum(group[i][1] for group in groups) / counts[i] for i in range(len(operations))) / len(operations)
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        draws = [groups[rng.randrange(len(groups))] for _ in groups]
        denominator = [sum(group[i][0] for group in draws) for i in range(len(operations))]
        if not all(denominator):
            continue
        value = sum(sum(group[i][1] for group in draws) / denominator[i]
                    for i in range(len(operations))) / len(operations)
        samples.append(value)
    samples.sort()
    return {"groups": len(groups), "n_by_operation": dict(zip(operations, counts, strict=True)),
        "delta_right_minus_left": effect,
        "cluster_bootstrap_95_percentile": [samples[int(.025*(len(samples)-1))], samples[int(.975*(len(samples)-1))]]
            if len(groups) >= 30 and len(samples) >= replicates * .95 else None,
        "bootstrap_replicates_used": len(samples)}


def describe(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": values[0], "p10": values[int(.1 * (len(values) - 1))],
            "median": statistics.median(values), "mean": statistics.mean(values),
            "p90": values[int(.9 * (len(values) - 1))], "max": values[-1],
            "negative_count": sum(x < 0 for x in values)}


def training_diagnostics(path):
    training = json.loads((path / "result.json").read_text(encoding="utf8"))
    if training.get("status") != "complete" or training.get("config_sha256") != sha(CONFIG):
        raise ValueError(f"Invalid training record: {path}")
    groups = collections.defaultdict(lambda: {"pair_exposures": 0, "aux_below_1e_6": 0,
                                               "gradient_observations": []})
    with (path / "train_log.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            entry = json.loads(line)
            for row in entry["examples"]:
                group = groups[row["operation"]]
                group["pair_exposures"] += 1
                if row["aux"] is not None:
                    group["aux_below_1e_6"] += int(row["aux"] < 1e-6)
                diagnostic = row.get("gradient_diagnostic")
                if diagnostic:
                    group["gradient_observations"].append({"pair_id": row["pair_id"], "epoch": entry["epoch"],
                        "optimizer_step_before_update": entry["step"] - 1, **diagnostic})
    if sum(group["pair_exposures"] for group in groups.values()) != training["pair_exposures"]:
        raise ValueError(f"Training log is incomplete: {path}")
    observations = sum(len(group["gradient_observations"]) for group in groups.values())
    if observations != training["gradient_diagnostic_count"]:
        raise ValueError(f"Gradient observations do not match training marker: {path}")
    for group in groups.values():
        group["gradient_cosine_distribution"] = describe([x.get("gradient_cosine") for x in group["gradient_observations"]])
        group["aux_to_sft_gradient_norm_ratio_distribution"] = describe(
            [x.get("weighted_aux_to_sft_gradient_norm") for x in group["gradient_observations"]])
    return {"training": {k: training[k] for k in ("optimizer_steps", "pair_exposures", "initial_lora_sha256",
        "order_sha256", "training_seconds_excluding_model_load_and_save", "forward_input_tokens_including_repetition",
        "max_allocated_gpu_gib", "gradient_config_sha256", "gradient_sample_sha256", "gradient_diagnostic_count")},
        "by_operation": groups}


def main():
    cfg = config()
    out = ROOT / cfg["output_dir"]
    dest = out / "summary_candidate_validation_v0_1.json"
    review_path = out / "response_review_examples_v0_1.jsonl"
    if dest.exists() or review_path.exists():
        raise FileExistsError("Refusing to overwrite a summary or review file")
    expanded = ROOT / json.loads((ROOT / cfg["expanded_config"]).read_text(encoding="utf8"))["output_dir"]
    data, costs, train = {}, {}, {}
    for dataset in ("paired", "broad"):
        for method in cfg["paired_baselines"]:
            path = (out / "evaluation/paired" / method) if dataset == "paired" else (expanded / "evaluation" / method)
            data[(dataset, "base", method)], metrics = records(path, cfg, normalize_old=dataset == "broad")
            costs[f"{dataset}/base/{method}"] = metrics["cost"]
        for seed in cfg["seeds"]:
            for method in cfg["methods"]:
                rows, metrics = records(out / "evaluation" / dataset / str(seed) / method, cfg)
                data[(dataset, seed, method)] = rows
                costs[f"{dataset}/{seed}/{method}"] = metrics["cost"]
                if dataset == "paired":
                    train[f"{seed}/{method}"] = training_diagnostics(out / "adapters" / str(seed) / method)
    rates = {}
    for (dataset, seed, method), rows in data.items():
        label = f"{dataset}/{seed}/{method}"
        # A same-group zero comparator makes the paired difference equal the success rate.
        zero = [dict(row, proxy={"proxy_success": False}) for row in rows]
        operation_rates = {}
        for op in cfg["operations"]:
            comparison = paired([r for r in zero if r["operation"] == op],
                [r for r in rows if r["operation"] == op], cfg["bootstrap_seed"],
                "rate/" + label + "/" + op, cfg["bootstrap_replicates"])
            operation_rates[op] = {"n": comparison["n"], "groups": comparison["groups"],
                "successes": comparison["right_only"], "proxy_success_rate": comparison["delta_right_minus_left"],
                "cluster_bootstrap_95_percentile": comparison["cluster_bootstrap_95_percentile"]}
        local_seed = int(hashlib.sha256(("rate/" + label).encode()).hexdigest()[:16], 16) ^ cfg["bootstrap_seed"]
        macro = macro_effect(zero, rows, cfg["operations"], local_seed, cfg["bootstrap_replicates"])
        macro["proxy_success_rate"] = macro.pop("delta_right_minus_left")
        rates[label] = {"macro": macro, "operations": operation_rates}
    comparisons = {}
    for dataset in ("paired", "broad"):
        for seed in cfg["seeds"]:
            comparisons_to_run = [((seed, "F0"), (seed, "A1")), ((seed, "F0"), (seed, "F1")),
                ((seed, "F0"), (seed, "F1T")), ((seed, "F1T"), (seed, "A1G")),
                (("base", "BASE"), (seed, "F0")), (("base", "BASE_GUIDED"), (seed, "A1")),
                (("base", "BASE_SKILL"), (seed, "A1"))]
            for (lseed, lm), (rseed, rm) in comparisons_to_run:
                left, right = data[(dataset, lseed, lm)], data[(dataset, rseed, rm)]
                label = f"{dataset}/{seed}/{lm}_to_{rm}"
                op_results = {}
                for op in cfg["operations"]:
                    op_results[op] = paired([r for r in left if r["operation"] == op],
                        [r for r in right if r["operation"] == op], cfg["bootstrap_seed"],
                        label + "/" + op, cfg["bootstrap_replicates"])
                local_seed = int(hashlib.sha256(label.encode()).hexdigest()[:16], 16) ^ cfg["bootstrap_seed"]
                comparisons[label] = {"macro": macro_effect(left, right, cfg["operations"], local_seed,
                                                            cfg["bootstrap_replicates"]), "operations": op_results}
    review = []
    seed = cfg["seeds"][0]
    for dataset in ("paired", "broad"):
        control = {r["sample_id"]: r for r in data[(dataset, seed, "F0")]}
        candidate = {r["sample_id"]: r for r in data[(dataset, seed, "A1")]}
        skill = {r["sample_id"]: r for r in data[(dataset, "base", "BASE_SKILL")]}
        for op in cfg["operations"]:
            ids = sorted((sid for sid, row in control.items() if row["operation"] == op),
                key=lambda sid: hashlib.sha256(f"{cfg['bootstrap_seed']}|review|{dataset}|{sid}".encode()).hexdigest())[:4]
            for sid in ids:
                x, y, z = control[sid], candidate[sid], skill[sid]
                item = {"review_status": "not_reviewed", "selection": "deterministic sample by function",
                    "dataset": dataset, "operation": op, "sample_id": sid, "seed": seed,
                    "source_group_component": x["source_group_component"],
                    "F0_proxy": x["proxy"], "A1_proxy": y["proxy"], "BASE_SKILL_proxy": z["proxy"]}
                if dataset == "paired":
                    item.update(views=x["views"], F0=x["final_outputs"], A1=y["final_outputs"],
                                BASE_SKILL=z["final_outputs"])
                else:
                    item.update(instruction=x["instruction"], reference=x["reference"],
                                F0=x["final_output"], A1=y["final_output"], BASE_SKILL=z["final_output"])
                review.append(item)
    with review_path.open("x", encoding="utf8", newline="\n") as handle:
        for item in review:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    ranges = {}
    for dataset in ("paired", "broad"):
        for name in ("F0_to_A1", "F0_to_F1", "F0_to_F1T", "F1T_to_A1G", "BASE_to_F0",
                     "BASE_GUIDED_to_A1", "BASE_SKILL_to_A1"):
            vals = [comparisons[f"{dataset}/{seed}/{name}"]["macro"]["delta_right_minus_left"] for seed in cfg["seeds"]]
            ranges[f"{dataset}/{name}"] = {"values_by_seed": dict(zip(map(str, cfg["seeds"]), vals, strict=True)),
                                           "min": min(vals), "max": max(vals)}
    result = {"status": "complete", "config_sha256": sha(CONFIG), "rates": rates, "comparisons": comparisons,
        "macro_effect_ranges_across_training_seeds": ranges, "training_and_gradient_diagnostics": train,
        "generation_costs": costs, "review_examples": {"count": len(review), "status": "not_reviewed",
        "path": str(review_path.relative_to(ROOT)), "sha256": sha(review_path)}, "limitations": cfg["limitations"]}
    with dest.open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("A1_SCALED_SUMMARY_COMPLETE", json.dumps({"comparisons": len(comparisons),
        "review_examples": len(review)}), flush=True)


if __name__ == "__main__":
    main()
