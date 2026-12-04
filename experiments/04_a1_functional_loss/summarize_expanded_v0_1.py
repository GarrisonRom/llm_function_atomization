#!/usr/bin/env python3
"""Summarize matched full-development A1 results and prepare evidence review."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from expanded_common_v0_1 import CONFIG, load_development, read_cfg
from expanded_statistics_v0_1 import paired, rate


def quick_summary(rows):
    n = len(rows)
    return {"n": n, "groups": len({row["source_group_component"] for row in rows}),
        "proxy_success": sum(bool(row["proxy"]["proxy_success"]) for row in rows),
        "format_valid": sum(bool(row["proxy"]["format_valid"]) for row in rows),
        "retries": sum(bool(row["retry_used"]) for row in rows)}


def choose_review_rows(rows, groups, seed, maximum=24):
    strata = collections.defaultdict(list)
    for row in rows:
        value = hashlib.sha256(f"{seed}|{row['operation']}|{row['sample_id']}".encode()).hexdigest()
        strata[row["stratum"]].append((value, row))
    for values in strata.values():
        values.sort(reverse=True, key=lambda x: x[0])
    selected, used = [], set()
    while len(selected) < maximum and any(strata.values()):
        for name in sorted(strata):
            while strata[name] and len(selected) < maximum:
                row = strata[name].pop()[1]
                cluster = groups[(row["operation"], row["sample_id"])]
                if cluster not in used:
                    selected.append(row)
                    used.add(cluster)
                    break
    return selected


def main():
    cfg = read_cfg()
    root = ROOT / cfg["output_dir"]
    audit = json.loads((root / "data_audit.json").read_text(encoding="utf8"))
    rows, groups, metadata = load_development(cfg)
    if audit.get("status") != "complete" or audit.get("data") != metadata:
        raise ValueError("Dataset audit mismatch")
    summary_path = root / "summary_candidate_validation_v0_1.json"
    review_path = root / "evidence_review_queue_v0_1.jsonl"
    review_key_path = root / "evidence_review_key_v0_1.json"
    if any(path.exists() for path in (summary_path, review_path, review_key_path)):
        raise FileExistsError("Summary or review files already exist")
    records = {}
    expected = {(op, r["sample_id"]) for op in cfg["operations"] for r in rows[op]}
    for method in cfg["methods"]:
        path = root / "evaluation" / method / "predictions.jsonl"
        metrics = json.loads((path.parent / "metrics.json").read_text(encoding="utf8"))
        if (metrics.get("status") != "complete" or metrics.get("config_sha256") != sha(CONFIG)
                or metrics.get("data_audit_sha256") != sha(root / "data_audit.json")
                or metrics.get("predictions_sha256") != sha(path)):
            raise ValueError(f"Invalid evaluation marker or hash: {method}")
        with path.open(encoding="utf8") as handle:
            values = [json.loads(line) for line in handle]
        actual = {(r["operation"], r["sample_id"]) for r in values}
        if len(actual) != len(values) or actual != expected:
            raise ValueError(f"Mismatched evaluation identities: {method}")
        for item in values:
            if item["source_group_component"] != groups[(item["operation"], item["sample_id"])]:
                raise ValueError(f"Mismatched component in {method}")
        records[method] = values
    rates, strata, breakdowns, comparisons = {}, {}, {}, {}
    for method, values in records.items():
        for op in cfg["operations"]:
            subset = [x for x in values if x["operation"] == op]
            rates[f"{method}/{op}"] = rate(subset, cfg["bootstrap_seed"],
                f"expanded|rate|{method}|{op}", cfg["bootstrap_replicates"])
            by_stratum = collections.defaultdict(list)
            for item in subset:
                by_stratum[item["stratum"]].append(item)
            for name, items in sorted(by_stratum.items()):
                strata[f"{method}/{name}"] = quick_summary(items)
            for field in ("language", "source_id"):
                by_field = collections.defaultdict(list)
                for item in subset:
                    by_field[item[field]].append(item)
                for name, items in sorted(by_field.items()):
                    breakdowns[f"{method}/{op}/{field}/{name}"] = quick_summary(items)
    for left, right in [cfg["primary_pair"]] + cfg["secondary_pairs"]:
        for op in cfg["operations"]:
            lhs = [x for x in records[left] if x["operation"] == op]
            rhs = [x for x in records[right] if x["operation"] == op]
            comparisons[f"{left}_to_{right}/{op}"] = paired(lhs, rhs, cfg["bootstrap_seed"],
                f"expanded|paired|{left}|{right}|{op}", cfg["bootstrap_replicates"])
            if [left, right] == cfg["primary_pair"]:
                names = sorted({x["stratum"] for x in lhs})
                for name in names:
                    comparisons[f"{left}_to_{right}/{name}"] = paired(
                        [x for x in lhs if x["stratum"] == name], [x for x in rhs if x["stratum"] == name],
                        cfg["bootstrap_seed"], f"expanded|paired|{left}|{right}|{name}", cfg["bootstrap_replicates"])
    prediction_map = {method: {(r["operation"], r["sample_id"]): r for r in values} for method, values in records.items()}
    selected = [item for op in cfg["operations"] for item in choose_review_rows(rows[op], groups, cfg["bootstrap_seed"])]
    review_records, review_key = [], {}
    for sample in selected:
        key = (sample["operation"], sample["sample_id"])
        for method in cfg["methods"]:
            item = prediction_map[method][key]
            review_id = hashlib.sha256(f"{cfg['bootstrap_seed']}|review|{method}|{key[0]}|{key[1]}".encode()).hexdigest()[:24]
            review_key[review_id] = {"method": method, "sample_id": key[1], "operation": key[0]}
            review_records.append({"review_id": review_id, "operation": key[0], "stratum": sample["stratum"],
                "language": sample["language"], "instruction": sample["instruction"],
                "source_reference": sample["target"], "model_response": item["final_output"]["text"],
                "review_status": "not_reviewed", "review": {"answer": None, "evidence": None,
                    "reasoning": None, "notes": None}})
    review_records.sort(key=lambda r: r["review_id"])
    with review_path.open("x", encoding="utf8", newline="\n") as handle:
        for item in review_records:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    review_key_path.write_text(json.dumps(review_key, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    result = {"status": "complete", "split": "candidate_validation", "data": metadata,
        "rates": rates, "strata": strata, "language_and_source_breakdowns": breakdowns,
        "paired_comparisons": comparisons,
        "bootstrap": {"replicates": cfg["bootstrap_replicates"], "seed": cfg["bootstrap_seed"],
            "unit": "connected component of recorded source group keys, sampled with replacement",
            "interval": "percentile 95%, omitted for fewer than 30 groups"},
        "review_queue": {"source_samples": len(selected), "responses": len(review_records),
            "review_status": "not_reviewed", "queue_sha256": sha(review_path), "key_sha256": sha(review_key_path),
            "limitations": ["Methods are omitted from the queue but output style may reveal the condition.",
                "Selection is stratified and small; review must not be represented as random population prevalence."]},
        "config_sha256": sha(CONFIG), "data_audit_sha256": sha(root / "data_audit.json"),
        "summary_script_sha256": sha(Path(__file__)), "statistics_script_sha256": sha(ROOT / "experiments/04_a1_functional_loss/expanded_statistics_v0_1.py"),
        "limitations": cfg["limitations"] + ["Development intervals are exploratory and not adjusted for multiple comparisons.",
            "The prepared evidence review queue is not yet a semantic or human review."]}
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_EXPANDED_SUMMARY_COMPLETE", json.dumps({"rows": metadata["rows"],
        "review_samples": len(selected), "review_responses": len(review_records)}), flush=True)


if __name__ == "__main__":
    main()
