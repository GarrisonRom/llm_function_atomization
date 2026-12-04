#!/usr/bin/env python3
"""Assemble a traceable TAFFC relevance inventory and plot-ready result tables.

This script republishes reported values; it does not re-score data or validate
the scientific claims. Every series carries a source file and a limitation.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "taffc_evidence_20261126"
PAPER_RUN = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
RESET_RUN = ROOT / "outputs/experiments/research_reset_v0_1"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rel(path: str) -> str:
    return path.replace("\\", "/")


def flatten_numeric(value: Any, path: str = "") -> list[tuple[str, int | float | str]]:
    """Return every numeric JSON leaf with its JSON-path-like source location."""
    rows: list[tuple[str, int | float | str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            rows.extend(flatten_numeric(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(flatten_numeric(child, f"{path}[{index}]"))
    elif isinstance(value, bool):
        rows.append((path, value))
    elif isinstance(value, (int, float)):
        rows.append((path, value if not isinstance(value, float) or math.isfinite(value) else str(value)))
    return rows


def read_json_scalar_rows() -> list[dict[str, Any]]:
    """Export numeric leaves from result-like JSON files without filtering by outcome."""
    rows: list[dict[str, Any]] = []
    pattern = re.compile(r"(summary|metrics|result|audit|comparison|diagnostic)", re.I)
    for base in (ROOT / "outputs" / "experiments", ROOT / "outputs" / "figures"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.json")):
            if not pattern.search(path.name):
                continue
            try:
                obj = load_json(path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            source = rel(str(path.relative_to(ROOT)))
            relative_parts = path.relative_to(base).parts
            run = relative_parts[0] if relative_parts else ""
            for json_path, value in flatten_numeric(obj):
                rows.append({
                    "experiment_root": run,
                    "source_file": source,
                    "json_path": json_path,
                    "value": value,
                    "value_type": "boolean" if isinstance(value, bool) else ("nonfinite_number_as_text" if isinstance(value, str) else "numeric"),
                    "top_status": obj.get("status", "") if isinstance(obj, dict) else "",
                    "top_operation": obj.get("operation", "") if isinstance(obj, dict) else "",
                    "top_condition": obj.get("condition", "") if isinstance(obj, dict) else "",
                    "top_split": obj.get("split", "") if isinstance(obj, dict) else "",
                    "top_n": obj.get("n", "") if isinstance(obj, dict) else "",
                })
    return rows


def build_artifact_index() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Index local experiment/figure artifacts and extract Markdown table rows."""
    artifacts: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    roots = [ROOT / "outputs" / "experiments", ROOT / "outputs" / "figures",
             ROOT / "docs" / "research", ROOT / "paper" / "outline"]
    for base in roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or OUT in path.parents:
                continue
            relative = rel(str(path.relative_to(ROOT)))
            root_name = path.relative_to(base).parts[0] if path.relative_to(base).parts else ""
            name = path.name.lower()
            if path.suffix.lower() in {".png", ".pdf", ".svg", ".jpg", ".webp"}:
                kind = "figure_or_render"
            elif path.suffix.lower() in {".npz", ".npy", ".safetensors", ".pt", ".bin"}:
                kind = "numeric_or_model_array"
            elif path.suffix.lower() == ".jsonl":
                kind = "record_level_data_or_log"
            elif path.suffix.lower() == ".json":
                kind = "structured_result" if re.search(r"summary|metrics|result|audit|comparison|diagnostic", name) else "structured_metadata"
            elif path.suffix.lower() == ".md":
                kind = "research_report_or_protocol"
            else:
                kind = "other_artifact"
            artifacts.append({
                "artifact_root": base.name,
                "experiment_or_report_group": root_name,
                "relative_path": relative,
                "artifact_kind": kind,
                "extension": path.suffix.lower(),
                "bytes": path.stat().st_size,
                "taffc_relation": "technical_context_or_diagnostic; no direct user-affect outcome unless separately stated",
                "selection_policy": "indexed regardless of result direction, methodological status, or data concerns",
            })
            if path.suffix.lower() == ".md":
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                table_index = 0
                line_index = 0
                while line_index < len(lines):
                    if "|" not in lines[line_index]:
                        line_index += 1
                        continue
                    block: list[str] = []
                    while line_index < len(lines) and "|" in lines[line_index]:
                        block.append(lines[line_index].strip())
                        line_index += 1
                    if len(block) < 2:
                        continue
                    parsed = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in block]
                    if len(parsed) < 2:
                        continue
                    table_index += 1
                    header = parsed[0]
                    for data_index, cells in enumerate(parsed[1:], start=1):
                        if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                            continue
                        table_rows.append({
                            "source_file": relative,
                            "table_index": table_index,
                            "row_index": data_index,
                            "header_json": json.dumps(header, ensure_ascii=False),
                            "cells_json": json.dumps(cells, ensure_ascii=False),
                            "raw_row": block[data_index],
                        })
    taffc_draft = ROOT / "TAFFC_认知情感计算_摘要与引言初稿.md"
    if taffc_draft.exists():
        artifacts.append({
            "artifact_root": "paper_draft",
            "experiment_or_report_group": "TAFFC_co-writing_affect_draft",
            "relative_path": rel(str(taffc_draft.relative_to(ROOT))),
            "artifact_kind": "research_draft",
            "extension": ".md",
            "bytes": taffc_draft.stat().st_size,
            "taffc_relation": "Primary source for the planned 2x2 user study and statement that user outcomes are not yet collected.",
            "selection_policy": "Included as the paper-scope source, not an experimental outcome.",
        })
    return artifacts, table_rows


def metric_json_rows() -> list[dict[str, Any]]:
    """Normalize every local metrics.json group into one raw-value-per-row table."""
    rows: list[dict[str, Any]] = []
    base = ROOT / "outputs" / "experiments"
    for path in sorted(base.rglob("metrics.json")):
        try:
            obj = load_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        relative = path.relative_to(base).parts
        run = relative[0] if relative else ""
        operation = obj.get("operation", "")
        condition = obj.get("condition", path.parent.name)
        split = obj.get("split", "")
        groups = obj.get("groups")
        if not isinstance(groups, dict) or not groups:
            groups = {"overall": {key: value for key, value in obj.items() if isinstance(value, (int, float)) and not isinstance(value, bool)}}
        for subgroup, values in groups.items():
            if not isinstance(values, dict):
                continue
            for metric, value in values.items():
                if isinstance(value, bool):
                    value = int(value)
                if not isinstance(value, (int, float)):
                    continue
                if isinstance(value, float) and not math.isfinite(value):
                    value = str(value)
                rows.append({
                    "experiment_root": run,
                    "operation": operation,
                    "condition": condition,
                    "split": split,
                    "subgroup": subgroup,
                    "metric": metric,
                    "value": value,
                    "n_answers": values.get("n", obj.get("n", "")),
                    "status": obj.get("status", ""),
                    "source_file": rel(str(path.relative_to(ROOT))),
                    "taffc_use": "technical functional-task performance/context only; no participant affect measure",
                    "metric_note": "Raw recorded count/value; no denominator or score interpretation inferred by this export.",
                })
    return rows


def extract_final_test_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract wide and long subgroup results from completed mixed/final test summaries."""
    wide_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    paths = [
        ROOT / "outputs/experiments/scale_four_operations_v0_1/summary_mixed_final_test_v0_1.json",
        ROOT / "outputs/experiments/scale_four_operations_v0_2/summary_final_test_v0_2.json",
    ]
    for path in paths:
        if not path.exists():
            continue
        obj = load_json(path)
        split = obj.get("split", "")
        limitations = obj.get("limitations", [])
        if isinstance(limitations, dict):
            limitations = [f"{key}: {value}" for key, value in limitations.items()]
        limit_text = " | ".join(str(item) for item in limitations)
        summary = obj.get("summary", {})
        if not isinstance(summary, dict):
            continue
        for operation, conditions in summary.items():
            if not isinstance(conditions, dict):
                continue
            for condition, condition_data in conditions.items():
                if not isinstance(condition_data, dict):
                    continue
                groups = condition_data.get("groups")
                if not isinstance(groups, dict) or not groups:
                    groups = {"overall": condition_data}
                for subgroup, metrics in groups.items():
                    if not isinstance(metrics, dict):
                        continue
                    n = metrics.get("n", condition_data.get("n", ""))
                    row = {
                        "experiment_root": path.parent.name,
                        "operation": operation,
                        "condition": condition,
                        "split": split,
                        "subgroup": subgroup,
                        "n_answers": n,
                        "proxy_success": metrics.get("proxy_success", ""),
                        "proxy_success_rate": (metrics["proxy_success"] / n) if isinstance(n, (int, float)) and n and isinstance(metrics.get("proxy_success"), (int, float)) else "",
                        "format_valid": metrics.get("format_valid", ""),
                        "format_valid_rate": (metrics["format_valid"] / n) if isinstance(n, (int, float)) and n and isinstance(metrics.get("format_valid"), (int, float)) else "",
                        "public_pass": metrics.get("public_pass", ""),
                        "hidden_pass": metrics.get("hidden_pass", ""),
                        "model_generations": condition_data.get("model_generations", ""),
                        "input_tokens": condition_data.get("input_tokens", ""),
                        "output_tokens": condition_data.get("output_tokens", ""),
                        "wall_seconds_batched": condition_data.get("wall_seconds_batched", ""),
                        "training_steps": "",
                        "result_status": obj.get("status", ""),
                        "source_file": rel(str(path.relative_to(ROOT))),
                        "taffc_use": "technical task-performance proxy only; not participant experience or affect evidence",
                        "limitations": limit_text,
                    }
                    wide_rows.append(row)
                    for metric, value in metrics.items():
                        if isinstance(value, bool):
                            value = int(value)
                        if not isinstance(value, (int, float)):
                            continue
                        if isinstance(value, float) and not math.isfinite(value):
                            value = str(value)
                        if metric in ("proxy_success", "format_valid") and isinstance(n, (int, float)) and n:
                            rate = value / n
                            rate_num = value
                            rate_den = n
                        else:
                            rate = ""
                            rate_num = ""
                            rate_den = ""
                        long_rows.append({
                            "experiment_root": path.parent.name,
                            "operation": operation,
                            "condition": condition,
                            "split": split,
                            "subgroup": subgroup,
                            "metric": metric,
                            "raw_value": value,
                            "rate_value_if_count_metric": rate,
                            "rate_numerator": rate_num,
                            "rate_denominator": rate_den,
                            "n_answers": n,
                            "result_status": obj.get("status", ""),
                            "source_file": rel(str(path.relative_to(ROOT))),
                            "taffc_use": "technical task-performance proxy only; not participant experience or affect evidence",
                            "limitations": limit_text,
                        })
    return wide_rows, long_rows


def extract_final_test_contrasts() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = [
        ROOT / "outputs/experiments/scale_four_operations_v0_1/summary_mixed_final_test_v0_1.json",
        ROOT / "outputs/experiments/scale_four_operations_v0_2/summary_final_test_v0_2.json",
    ]
    for path in paths:
        if not path.exists():
            continue
        obj = load_json(path)
        comparisons = obj.get("comparisons", obj.get("contrasts", {}))
        if not isinstance(comparisons, dict):
            continue
        for operation, operation_contrasts in comparisons.items():
            if not isinstance(operation_contrasts, dict):
                continue
            for name, values in operation_contrasts.items():
                if not isinstance(values, dict):
                    continue
                conditions = name.split("_minus_", maxsplit=1)
                if "n" in values:
                    subgroups = [("overall", values)]
                else:
                    subgroups = [(subgroup, subgroup_values) for subgroup, subgroup_values in values.items()
                                 if isinstance(subgroup_values, dict) and "n" in subgroup_values]
                for subgroup, subgroup_values in subgroups:
                    ci = subgroup_values.get("paired_bootstrap_95pct", subgroup_values.get("bootstrap_ci95", ["", ""]))
                    if not isinstance(ci, list) or len(ci) < 2:
                        ci = ["", ""]
                    rows.append({
                        "experiment_root": path.parent.name,
                        "split": obj.get("split", ""),
                        "operation": operation,
                        "contrast": name,
                        "subgroup": subgroup,
                        "condition_a": conditions[0] if len(conditions) == 2 else "",
                        "condition_b": conditions[1] if len(conditions) == 2 else "",
                        "n_answers": subgroup_values.get("n", ""),
                        "a_success": subgroup_values.get("a_success", ""),
                        "b_success": subgroup_values.get("b_success", ""),
                        "a_only": subgroup_values.get("a_only", ""),
                        "b_only": subgroup_values.get("b_only", ""),
                        "paired_difference_a_minus_b": subgroup_values.get("difference", ""),
                        "bootstrap_ci95_low": ci[0],
                        "bootstrap_ci95_high": ci[1],
                        "mcnemar_exact_two_sided_p": subgroup_values.get("mcnemar_exact_two_sided_p", ""),
                        "source_file": rel(str(path.relative_to(ROOT))),
                        "result_status": obj.get("status", ""),
                        "taffc_use": "technical model comparison only; not participant experience or affect evidence",
                        "limitations": "One training seed; interval resamples examples rather than independently trained models; proxy outcomes and test-reference exposure limitations are listed in source JSON.",
                    })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot: list[dict[str, Any]] = []
    numeric_json_rows = read_json_scalar_rows()
    artifacts, markdown_tables = build_artifact_index()
    archived_metrics = metric_json_rows()
    final_test_wide, final_test_long = extract_final_test_rows()
    final_test_contrasts = extract_final_test_contrasts()
    write_csv(OUT / "structured_json_numeric_fields.csv", numeric_json_rows)
    write_csv(OUT / "result_artifact_index.csv", artifacts)
    write_csv(OUT / "markdown_result_tables.csv", markdown_tables)
    write_csv(OUT / "all_metrics_long.csv", archived_metrics)
    write_csv(OUT / "final_test_conditions_wide.csv", final_test_wide)
    write_csv(OUT / "final_test_metrics_long.csv", final_test_long)
    write_csv(OUT / "final_test_contrasts.csv", final_test_contrasts)

    run_inventory: list[dict[str, Any]] = []
    for run in sorted({row["experiment_or_report_group"] for row in artifacts if row["artifact_root"] == "experiments"}):
        run_artifacts = [row for row in artifacts if row["artifact_root"] == "experiments" and row["experiment_or_report_group"] == run]
        run_inventory.append({
            "experiment_root": run,
            "artifact_count": len(run_artifacts),
            "structured_result_count": sum(row["artifact_kind"] == "structured_result" for row in run_artifacts),
            "record_level_jsonl_count": sum(row["artifact_kind"] == "record_level_data_or_log" for row in run_artifacts),
            "array_or_checkpoint_count": sum(row["artifact_kind"] == "numeric_or_model_array" for row in run_artifacts),
            "image_or_render_count": sum(row["artifact_kind"] == "figure_or_render" for row in run_artifacts),
            "taffc_relation": "Technical/operational evidence only unless a specific row measures participant experience or affect; the draft contains no such user outcome data.",
            "selection_policy": "All local artifacts retained in the index regardless of outcome or methodological concerns.",
        })
    write_csv(OUT / "experiment_root_inventory.csv", run_inventory)

    def add(study: str, experiment: str, subgroup: str, metric: str, value: Any,
            unit: str, source: str, source_kind: str, status: str,
            taffc_use: str, caveat: str, **kwargs: Any) -> dict[str, Any]:
        row = {
            "study": study, "experiment": experiment, "subgroup": subgroup,
            "metric": metric, "value": value, "unit": unit,
            "condition": kwargs.pop("condition", ""),
            "operation": kwargs.pop("operation", ""),
            "n_answers": kwargs.pop("n_answers", ""),
            "n_material_groups": kwargs.pop("n_material_groups", ""),
            "n_batches": kwargs.pop("n_batches", ""),
            "n_seeds": kwargs.pop("n_seeds", ""),
            "numerator": kwargs.pop("numerator", ""),
            "denominator": kwargs.pop("denominator", ""),
            "ci_low": kwargs.pop("ci_low", ""), "ci_high": kwargs.pop("ci_high", ""),
            "status": status, "taffc_use": taffc_use,
            "source_kind": source_kind, "source_file": rel(source), "caveat": caveat,
        }
        row.update(kwargs)
        plot.append(row)
        return row

    # Newer structural stability results (read directly from local JSON).
    stability_path = PAPER_RUN / "structure_stability_holdout_20261124_v1/summary.json"
    stability = load_json(stability_path)
    stability_rows: list[dict[str, Any]] = []
    for partition, data in stability["partitions"].items():
        ci = data.get("median_ari_group_bootstrap_95pct", [None, None])
        row = {
            "partition": partition, "answers": data["answers"],
            "material_groups": data["anonymous_material_groups"], "windows": data["windows"],
            "pairwise_ari_median": data["median_ari"], "pairwise_ari_min": data["min_ari"],
            "pairwise_ari_max": data["max_ari"], "group_bootstrap_ci95_low": ci[0],
            "group_bootstrap_ci95_high": ci[1], "bootstrap_repeats": data.get("bootstrap_repeats"),
            "source_file": rel(str(stability_path.relative_to(ROOT))),
            "status": "exploratory_reused_materials",
            "caveat": "k=16, five fixed centers share discovery data; none reached exact convergence; windows overlap.",
        }
        stability_rows.append(row)
        for metric, value, unit, low, high in [
            ("median_pairwise_ARI", data["median_ari"], "ARI", ci[0], ci[1]),
            ("min_pairwise_ARI", data["min_ari"], "ARI", "", ""),
            ("max_pairwise_ARI", data["max_ari"], "ARI", "", ""),
        ]:
            add("gradient_structure", "k16_multiseed_stability", partition, metric, value, unit,
                str(stability_path.relative_to(ROOT)), "summary_json", "exploratory_reused_materials",
                "background_only", row["caveat"], n_answers=data["answers"],
                n_material_groups=data["anonymous_material_groups"], n_seeds=5,
                ci_low=low, ci_high=high)
        for pair in data.get("pairs", []):
            add("gradient_structure", "k16_seed_pair_ARI", partition,
                f"ARI_seed_{pair['seed_a']}_vs_{pair['seed_b']}", pair["ari"], "ARI",
                str(stability_path.relative_to(ROOT)), "summary_json", "exploratory_reused_materials",
                "background_only", row["caveat"], n_answers=data["answers"],
                n_material_groups=data["anonymous_material_groups"], n_seeds=2)
    write_csv(OUT / "cluster_stability.csv", stability_rows)

    # Earlier k-selection result documented in the progress report.
    model_selection_source = "docs/research/20261123_2037_全流程实验进度与结构阶段诊断.md"
    k_rows = []
    for k, ari, silhouette, coverage, converged in [
        (4, .3581, .03446, 1.0, 1), (8, .5463, .03232, 1.0, 0),
        (16, .6652, .04175, 1.0, 0), (32, .5231, .04114, 1.0, 0),
    ]:
        row = {"k": k, "median_pairwise_ari": ari, "development_silhouette": silhouette,
               "development_coverage": coverage, "converged_initializations": converged,
               "initializations": 5, "source_file": model_selection_source,
               "status": "exploratory_posthoc_threshold_not_met",
               "caveat": "All k had median ARI below 0.7; 19/20 fits did not meet exact assignment convergence within 50 rounds."}
        k_rows.append(row)
        for metric, value, unit in [("median_pairwise_ARI", ari, "ARI"),
                                    ("development_silhouette", silhouette, "cosine-distance silhouette"),
                                    ("development_coverage", coverage, "proportion"),
                                    ("converged_initializations", converged, "of 5")]:
            add("gradient_structure", "anonymous_k_selection", f"k={k}", metric, value, unit,
                model_selection_source, "reported_markdown", "exploratory_posthoc_threshold_not_met",
                "background_only", row["caveat"], n_answers=800, n_seeds=5,
                numerator=converged if metric == "converged_initializations" else "",
                denominator=5 if metric == "converged_initializations" else "")
    write_csv(OUT / "cluster_k_selection.csv", k_rows)

    # Four-model answer-level weak-label classifier comparison (reported table).
    classifier_source = "docs/research/20261123_span多实例分类器探索对照结果.md"
    classifier_rows = []
    models = [
        ("numpy_linear", 1232, .7700, .7756, .7700, .7674, .3369, .4975, .9323),
        ("adamw_linear", 1232, .7700, .7673, .7700, .7662, .3960, .5583, .9316),
        ("histogram_MLP", 1298, .8113, .8114, .8113, .8112, .0607, .2752, .9529),
        ("span_MIL", 1514, .9463, .9470, .9463, .9464, .0276, .0770, .9953),
    ]
    for name, correct, acc, precision, recall, f1, ece, brier, auc in models:
        row = {"model": name, "n_answers": 1600, "material_groups": 1455,
               "correct": correct, "accuracy": acc, "macro_precision": precision,
               "macro_recall": recall, "macro_f1": f1, "ece_10_bins": ece,
               "brier_sum_mean": brier, "macro_ovr_auc": auc,
               "source_file": classifier_source, "status": "exploratory_weak_label_confirmation_reused",
               "caveat": "Answer-level weak labels; task family maps one-to-one to function for 14/14 families; confirmation reused; source/task/template confounding."}
        classifier_rows.append(row)
        for metric in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "ece_10_bins", "brier_sum_mean", "macro_ovr_auc"]:
            add("gradient_function_classifier", "four_model_comparison", name, metric, row[metric],
                "proportion_or_score", classifier_source, "reported_markdown",
                row["status"], "preliminary_technical_context_only", row["caveat"],
                n_answers=1600, n_material_groups=1455,
                numerator=correct if metric == "accuracy" else "",
                denominator=1600 if metric == "accuracy" else "")
    write_csv(OUT / "classifier_comparison.csv", classifier_rows)

    per_class = []
    per_class_data = [
        ("produce", .9055, .9100, .908, 38, 36),
        ("judge", .9826, .9900, .986, 7, 4),
        ("choose", .9895, .9450, .967, 4, 22),
        ("change", .9104, .9400, .925, 37, 24),
    ]
    for label, precision, recall, f1, fp, fn in per_class_data:
        row = {"weak_label": label, "support": 400, "precision": precision, "recall": recall,
               "f1": f1, "false_positive": fp, "false_positive_denominator": 1200,
               "false_negative": fn, "false_negative_denominator": 400,
               "source_file": "docs/research/20261123_回答级分类扩展指标与误判分析.md",
               "status": "exploratory_weak_label_confirmation_reused",
               "caveat": "These classify answer-level weak labels; they are not task-success scores or span truth."}
        per_class.append(row)
    write_csv(OUT / "classifier_per_class.csv", per_class)
    confusion = []
    matrix = [[364, 0, 2, 34], [1, 396, 1, 2], [19, 2, 378, 1], [18, 5, 1, 376]]
    labels = ["produce", "judge", "choose", "change"]
    for truth, values in zip(labels, matrix):
        for prediction, count in zip(labels, values):
            confusion.append({"true_weak_label": truth, "predicted_label": prediction,
                              "count": count, "source_file": classifier_source,
                              "status": "exploratory_weak_label_classification"})
    write_csv(OUT / "classifier_confusion_matrix_long.csv", confusion)

    # Source holdout: parse exact JSON. Each holdout set has only one operation.
    holdout_path = PAPER_RUN / "mil_source_holdout_20261123_v0_1/summary.json"
    holdout = load_json(holdout_path)
    source_rows = []
    for source_name, data in holdout["source_holdouts"].items():
        old = data["original_supervised_model_metrics"]
        new = data["holdout_model_metrics"]
        label = next(iter(data["heldout_class_counts"]))
        row = {"source": source_name, "heldout_operation": label,
               "answers": data["heldout_answers"], "material_groups": data["heldout_material_groups"],
               "source_seen_accuracy_or_recall": old["accuracy"],
               "source_heldout_accuracy_or_recall": new["accuracy"],
               "source_heldout_macro_f1": new["macro_f1"],
               "source_heldout_macro_precision": new["macro_precision"],
               "source_heldout_macro_recall": new["macro_recall"],
               "source_file": rel(str(holdout_path.relative_to(ROOT))),
               "status": "exploratory_supervised_stage_holdout_only",
               "caveat": "Anonymous structure saw heldout-source gradients without labels; source is confounded with task family; single-class holdout; not full-pipeline generalization."}
        source_rows.append(row)
        for metric in ["source_seen_accuracy_or_recall", "source_heldout_accuracy_or_recall",
                       "source_heldout_macro_f1", "source_heldout_macro_recall"]:
            add("source_generalization", "supervised_source_holdout", source_name, metric,
                row[metric], "proportion", str(holdout_path.relative_to(ROOT)), "summary_json",
                row["status"], "exploratory_limitation_only", row["caveat"],
                n_answers=row["answers"], n_material_groups=row["material_groups"])
    write_csv(OUT / "source_holdout.csv", source_rows)

    # Same-material source exposure pairing (exact JSON).
    exposure_path = PAPER_RUN / "mil_source_exposure_matched_20261124_v1/summary.json"
    exposure = load_json(exposure_path)
    exposure_rows = []
    for source_name, data in exposure["results"].items():
        paired = data["paired"]
        row = {"source": source_name, "answers": paired["answers"],
               "material_groups": paired["material_groups"],
               "baseline_accuracy_or_recall": paired["old_accuracy_or_single_class_recall"],
               "source_exposed_accuracy_or_recall": paired["new_accuracy_or_single_class_recall"],
               "difference": paired["new_minus_old"],
               "bootstrap_ci95_low": paired["paired_group_bootstrap_95pct"][0],
               "bootstrap_ci95_high": paired["paired_group_bootstrap_95pct"][1],
               "bootstrap_repeats": paired["bootstrap_repeats"],
               "source_file": rel(str(exposure_path.relative_to(ROOT))),
               "status": "exploratory_count_matched_source_exposure",
               "caveat": "Exposure replacement changes source/content/task; structure already saw source; same development/confirmation material reused; single seed."}
        exposure_rows.append(row)
        for metric in ["baseline_accuracy_or_recall", "source_exposed_accuracy_or_recall", "difference"]:
            add("source_generalization", "count_matched_source_exposure", source_name, metric,
                row[metric], "proportion_difference", str(exposure_path.relative_to(ROOT)), "summary_json",
                row["status"], "exploratory_limitation_only", row["caveat"],
                n_answers=row["answers"], n_material_groups=row["material_groups"],
                ci_low=row["bootstrap_ci95_low"] if metric == "difference" else "",
                ci_high=row["bootstrap_ci95_high"] if metric == "difference" else "")
    write_csv(OUT / "source_exposure_matched.csv", exposure_rows)

    # DeepSeek calibration status counts, not scores or accuracy.
    review_path = PAPER_RUN / "deepseek_thinking_calibration_20261125_v4/summary.json"
    review = load_json(review_path)
    rating_rows = []
    for criterion, counts in review["status_counts"].items():
        for state, count in counts.items():
            rating_rows.append({"criterion": criterion, "state": state, "count": count,
                                "answer_denominator": review["answers"],
                                "task_contracts": review["task_contracts"],
                                "source_file": rel(str(review_path.relative_to(ROOT))),
                                "status": review["status"],
                                "caveat": "Status frequency from one model plus same-model review and mechanical checks; not accuracy or condition win rate."})
            add("evaluation_calibration", "deepseek_v4_status_counts", criterion + ":" + state,
                "review_status_count", count, "answer_slots", str(review_path.relative_to(ROOT)),
                "summary_json", review["status"], "QA_diagnostic_only",
                "Counts mix model uncertainty, contract disagreements, citation checks and critic results.",
                n_answers=review["answers"], n_material_groups=64, numerator=count,
                denominator=review["answers"])
    write_csv(OUT / "deepseek_review_status_counts.csv", rating_rows)

    # Capture integrity result was reported in the progress memo; raw capture was not mirrored locally.
    capture_source = "docs/research/20261123_2037_全流程实验进度与结构阶段诊断.md"
    for metric, value, unit in [("answers_captured", 4800, "answers"),
                                ("batches", 600, "batches"),
                                ("target_tokens_including_eos", 459882, "tokens"),
                                ("candidate_spans", 4532470, "spans"),
                                ("max_batch_relative_reconstruction_error", 9.158229610361294e-6, "relative_error")]:
        add("gradient_capture", "fp32_token_gradient_capture", "four_operation_pool",
            metric, value, unit, capture_source, "reported_markdown", "reported_complete",
            "method_validation_only", "LoRA Q/V at layers 0,9,18,27; P=57,344, not full-model gradients; local raw capture not present.",
            n_answers=4800, n_batches=600)

    # A1 single-seed pilot: task-proxy pass counts and reference PPL.
    a1_source = "docs/research/function_gradient_weighting_results_v0_2.md"
    a1_counts = {
        "ordinary_sft": {"produce": (207, 400), "judge": (186, 279), "choose": (420, 560), "change": (310, 367)},
        "direction_weighted": {"produce": (201, 400), "judge": (183, 279), "choose": (423, 560), "change": (319, 367)},
        "random_weighted": {"produce": (210, 400), "judge": (180, 279), "choose": (421, 560), "change": (311, 367)},
    }
    a1_ppl = {"ordinary_sft": {"produce": 1.466, "judge": 1.016, "choose": 1.791, "change": 1.008},
              "direction_weighted": {"produce": 1.458, "judge": 1.016, "choose": 1.864, "change": 1.009},
              "random_weighted": {"produce": 1.432, "judge": 1.016, "choose": 1.823, "change": 1.008}}
    a1_seconds = {"ordinary_sft": 459.9, "direction_weighted": 1695.4, "random_weighted": 1730.3}
    for condition, tasks in a1_counts.items():
        for operation, (num, den) in tasks.items():
            add("training_method_pilot", "A1_function_gradient_loss_weighting", condition, "proxy_pass_count",
                num, "passed_items", a1_source, "reported_markdown", "single_seed_exploratory",
                "historical_method_result_not_taffc_user_outcome",
                "Task-specific automatic proxy; conditions differ in compute; source labels/reasons not fully reviewed.",
                numerator=num, denominator=den, operation=operation, condition=condition)
            add("training_method_pilot", "A1_function_gradient_loss_weighting", condition + ":" + operation,
                "reference_PPL", a1_ppl[condition][operation], "PPL", a1_source, "reported_markdown",
                "single_seed_exploratory", "historical_method_result_not_taffc_user_outcome",
                "PPL is fit to one reference text, not task correctness or human-likeness.",
                operation=operation, condition=condition)
        add("training_method_pilot", "A1_function_gradient_loss_weighting", condition,
            "training_time_seconds", a1_seconds[condition], "seconds", a1_source, "reported_markdown",
            "single_seed_exploratory", "efficiency_context_only",
            "Reported training time excludes model loading and checkpoint saving; gradient reference computation differs by condition.",
            condition=condition)

    # SCM-style SFT factor pilot: raw per-seed proxy counts from the report.
    scm_source = "docs/research/scm_factorial_development_results_v0_1.md"
    scm = {
        "token_mean_clip": {"produce": [195, 211, 201], "judge": [185, 182, 175], "choose": [429, 418, 425], "change": [325, 327, 331]},
        "sample_mean_clip": {"produce": [214, 216, 213], "judge": [185, 180, 184], "choose": [420, 424, 427], "change": [314, 321, 308]},
        "token_mean_no_clip": {"produce": [178, 192, 207], "judge": [169, 180, 175], "choose": [378, 401, 389], "change": [295, 301, 313]},
        "sample_mean_no_clip": {"produce": [198, 193, 211], "judge": [165, 158, 172], "choose": [423, 401, 412], "change": [286, 282, 287]},
    }
    denoms = {"produce": 400, "judge": 279, "choose": 560, "change": 367}
    for condition, tasks in scm.items():
        for operation, values in tasks.items():
            for idx, num in enumerate(values, start=1):
                add("training_method_pilot", "SCM_factorial_loss_reduction_x_clipping", condition,
                    "proxy_pass_count", num, "passed_items", scm_source, "reported_markdown",
                    "three_seed_exploratory", "historical_method_result_not_taffc_user_outcome",
                    "Candidate development set; automatic task-specific proxies; not human evaluation or final test.",
                    n_seeds=3, numerator=num, denominator=denoms[operation],
                    operation=operation, seed_index=idx, condition=condition)

    # LoRA location pilot.
    lora_source = "docs/research/lora_location_pilot_results_v0_2.md"
    lora = {
        "qv_r8": {"counts": {"produce": 211, "judge": 187, "choose": 427, "change": 331}, "params": 1605600, "seconds": 241, "gpu_gib": 17.22, "adapter_mb": 6.44},
        "qkvo_r4": {"counts": {"produce": 215, "judge": 185, "choose": 440, "change": 326}, "params": 1605600, "seconds": 254, "gpu_gib": 18.92, "adapter_mb": 6.46},
        "qkvo_r8": {"counts": {"produce": 202, "judge": 187, "choose": 430, "change": 333}, "params": 3211300, "seconds": 255, "gpu_gib": 18.95, "adapter_mb": 12.88},
        "qkvo_mlp_r8": {"counts": {"produce": 197, "judge": 180, "choose": 441, "change": 337}, "params": 8716300, "seconds": 297, "gpu_gib": 23.27, "adapter_mb": 34.92},
    }
    for condition, data in lora.items():
        for operation, num in data["counts"].items():
            add("training_method_pilot", "LoRA_location_and_capacity", condition,
                "proxy_pass_count", num, "passed_items", lora_source, "reported_markdown",
                "single_seed_exploratory", "historical_method_result_not_taffc_user_outcome",
                "Different functions use different proxy contracts; parameter budget and location are not fully isolated.",
                numerator=num, denominator=denoms[operation], operation=operation, condition=condition)
        for metric, value, unit in [("trainable_parameters", data["params"], "parameters"),
                                    ("training_time", data["seconds"], "seconds"),
                                    ("peak_allocated_memory", data["gpu_gib"], "GiB"),
                                    ("adapter_size", data["adapter_mb"], "MB")]:
            add("training_method_pilot", "LoRA_location_and_capacity", condition, metric, value,
                unit, lora_source, "reported_markdown", "single_seed_exploratory",
                "efficiency_context_only" if metric != "proxy_pass_count" else "historical_method_result_not_taffc_user_outcome",
                "Single seed; strict task-specific automatic proxy; location and parameter count change together in some contrasts.",
                condition=condition)

    # Span-direction NLL results (reported development summaries).
    direction_source = "docs/research/span_parameter_direction_results_20261119.md"
    ref_nll = {
        "produce": {"base": 2.249, "full_answer_gradient": .645, "main_span_gradient": .648, "equal_norm_random": 2.254, "equal_norm_forward": 2.232},
        "judge": {"base": 1.481, "full_answer_gradient": .309, "main_span_gradient": 1.314, "equal_norm_random": 1.485, "equal_norm_forward": 1.482},
        "choose": {"base": .867, "full_answer_gradient": .298, "main_span_gradient": 1.148, "equal_norm_random": .850, "equal_norm_forward": .857},
        "change": {"base": 1.280, "full_answer_gradient": .564, "main_span_gradient": .690, "equal_norm_random": 1.293, "equal_norm_forward": 1.272},
    }
    for operation, conditions in ref_nll.items():
        for condition, value in conditions.items():
            add("parameter_direction_pilot", "gradient_and_forward_directions", operation + ":" + condition,
                "reference_token_mean_NLL", value, "NLL", direction_source, "reported_markdown",
                "exploratory_development", "possible_technical_preliminary_only",
                "450 development answers per operation; fixed-reference likelihood is not free-generation quality; one estimated direction per operation.",
                n_answers=450, operation=operation, condition=condition)
    forward_nll = {
        "produce": {"base": 2.249, "forward_direction": 2.218, "random_direction": 2.254},
        "judge": {"base": 1.481, "forward_direction": 1.483, "random_direction": 1.481},
        "choose": {"base": .867, "forward_direction": .857, "random_direction": .784},
        "change": {"base": 1.280, "forward_direction": 1.177, "random_direction": 1.280},
    }
    for operation, conditions in forward_nll.items():
        for condition, value in conditions.items():
            add("parameter_direction_pilot", "forward_only_vs_random", operation + ":" + condition,
                "reference_token_mean_NLL", value, "NLL", direction_source, "reported_markdown",
                "exploratory_development", "possible_technical_preliminary_only",
                "One random direction per operation; step sizes selected on a separate tuning set but not an independent final test.",
                n_answers=450, operation=operation, condition=condition)

    # Supervised-guided direction SFT: NLL results from the report.
    supervised_source = "docs/research/supervised_direction_sft_results_20261120.md"
    supervised_nll = {
        "produce": {"ordinary_sft": 1.2811, "supervised_direction": 1.2826, "other_function_direction": 1.2852, "matched_random_direction": 1.2803, "matched_random_span": 1.2813},
        "judge": {"ordinary_sft": 2.0867, "supervised_direction": 2.1106, "other_function_direction": 2.1067, "matched_random_direction": 2.0898, "matched_random_span": 2.1094},
        "choose": {"ordinary_sft": 1.5404, "supervised_direction": 1.5435, "other_function_direction": 1.5371, "matched_random_direction": 1.5430, "matched_random_span": 1.5445},
        "change": {"ordinary_sft": 1.0628, "supervised_direction": 1.0770, "other_function_direction": 1.0677, "matched_random_direction": 1.0642, "matched_random_span": 1.0704},
    }
    for operation, conditions in supervised_nll.items():
        for condition, value in conditions.items():
            add("training_method_pilot", "supervised_span_direction_guided_SFT", operation + ":" + condition,
                "reference_token_mean_NLL", value, "NLL", supervised_source, "reported_markdown",
                "exploratory_single_seed", "historical_method_result_not_taffc_user_outcome",
                "32 same-source development answers per operation; prior SFT checkpoint; NLL is not answer quality; weak span labels and confounded sources.",
                n_answers=32, operation=operation, condition=condition)

    # TAFFC paper currently has no user-study outcome data. Create table schemas, not fake results.
    inventory = [
        {"experiment": "TAFFC 2x2 co-writing user study", "status": "planned_no_user_results", "headline_result": "none", "taffc_use": "primary study to run", "source_file": "TAFFC_认知情感计算_摘要与引言初稿.md", "note": "The draft explicitly says no user study has been run; cognitive-role x affective-adaptation outcomes are absent."},
        {"experiment": "Four-operation method comparison, v0.2 final test", "status": "completed_single_seed_proxy_scored", "headline_result": "SFT proxy pass counts: Produce 1037/2076; Judge 1201/1216; Choose 2610/2686; Change 700/703. Baselines and other methods retained in final_test_conditions_wide.csv.", "taffc_use": "optional system/function capability context; not evidence for affect, empathy, trust, satisfaction, or user writing benefit", "source_file": "outputs/experiments/scale_four_operations_v0_2/summary_final_test_v0_2.json", "note": "The source summary marks the run complete. Its own limitations say references, reasoning and AI feedback await independent human review; one seed; source/task distributions differ; project test references had prior assistant access; intervals resample examples, not training runs."},
        {"experiment": "Mixed-model versus specialist final-test comparison, v0.1", "status": "completed_exploratory_paired_proxy_comparison", "headline_result": "Per-operation paired differences and intervals retained in final_test_contrasts.csv.", "taffc_use": "optional technical comparison only", "source_file": "outputs/experiments/scale_four_operations_v0_1/summary_mixed_final_test_v0_1.json", "note": "Same source summary records one-seed and proxy-evaluation limitations; no user-affect measurement."},
        {"experiment": "SFT token-gradient capture and reconstruction", "status": "reported_complete", "headline_result": "4,800 answers; max relative reconstruction error 9.16e-6", "taffc_use": "method rationale only", "note": "Four-layer Q/V LoRA, P=57,344; no user or affect measure."},
        {"experiment": "Anonymous gradient structures", "status": "exploratory_stability_moderate", "headline_result": "k=16 median ARI about 0.67", "taffc_use": "technical background only", "note": "Posthoc threshold, reused groups, overlapping windows, incomplete exact convergence."},
        {"experiment": "Answer weak-label functional classifier", "status": "exploratory_high_internal_scores_with_shortcut_risk", "headline_result": "span MIL accuracy 94.63%, macro-F1 0.9464", "taffc_use": "preliminary model-role evidence only", "note": "Task-family/source confounding; no task-success or affective outcome."},
        {"experiment": "Source holdout / exposure", "status": "exploratory_transfer_diagnostic", "headline_result": "source-heldout accuracy drops sharply; source exposure restores it", "taffc_use": "limitation/diagnostic", "note": "Transductive structure and source-task confounding; not causal source-only effect."},
        {"experiment": "DeepSeek five-condition review", "status": "calibration_pending_direct_semantic_audit", "headline_result": "320 responses rated; 24/63 identical-answer groups disagree", "taffc_use": "evaluation limitation only", "note": "Same-model critique and mechanical checks; no reliable condition ranking."},
        {"experiment": "A1 gradient loss weighting", "status": "single_seed_exploratory", "headline_result": "mixed proxy changes; 3.7x training time", "taffc_use": "separate technical paper/background", "note": "Task-specific proxy outcomes, not user experience."},
        {"experiment": "SCM-style loss/clipping factorial", "status": "three_seed_exploratory", "headline_result": "12 full trainings; task-dependent proxy patterns", "taffc_use": "separate technical paper/background", "note": "Development proxies and incomplete semantic review."},
        {"experiment": "LoRA placement", "status": "single_seed_exploratory", "headline_result": "quality proxies vary with parameter budget and placement", "taffc_use": "separate technical paper/background", "note": "Does not test user perception or affective adaptation."},
        {"experiment": "Gradient/span parameter directions", "status": "development_exploratory", "headline_result": "reference NLL moves differently by task and direction", "taffc_use": "separate technical paper/background", "note": "NLL is not task success; sample and model scope limited."},
    ]
    write_csv(OUT / "experiment_inventory.csv", inventory)

    schemas = [
        {"table_id": "T0", "title": "Existing technical function-task results (optional context table)", "columns": "experiment_id; operation; method_or_condition; split; source_dataset; language; subgroup; metric; raw_value; numerator; denominator; n_answers; material_groups; seed; evaluator; contract_version; source_file; result_status; limitations; taffc_relevance", "unit": "answer, material group, training run, or model condition; state the unit for every metric", "data_status": "existing local project results; raw values retained in all_metrics_long.csv and structured_json_numeric_fields.csv", "analysis": "Do not pool with participant-level affect outcomes. Present as technical system/task evidence only, and keep failed, partial, proxy-scored, and exploratory rows identifiable."},
        {"table_id": "T1", "title": "2x2 experimental conditions", "columns": "condition_id; cognition_role (generic/role-based); affect_adaptation (off/on); assistant_policy; randomization_unit; n_assigned; n_completed", "unit": "participant or session (design to decide)", "data_status": "design only; values unavailable", "analysis": "describe four cells and manipulation implementation"},
        {"table_id": "T2", "title": "Participants and writing tasks", "columns": "condition_id; participant_count; task_count; prior_AI_writing_experience; task_domain; attrition_count; missingness", "unit": "participant/task", "data_status": "not collected", "analysis": "report recruitment, inclusion, exclusions and task allocation; demographics/ethics fields to be finalized"},
        {"table_id": "T3", "title": "Manipulation checks and experience outcomes", "columns": "outcome; scale_and_range; condition_id; n; mean; SD; CI95_low; CI95_high", "unit": "participant", "data_status": "not collected; scale choice pending", "analysis": "role clarity; perceived help-match; affective appropriateness; felt understood; perceived empathy; trust; satisfaction; emotion pre/post"},
        {"table_id": "T4", "title": "Writing/task outcomes", "columns": "outcome; rubric_or_code; condition_id; n_tasks; mean_or_rate; SD_or_CI; rater_agreement", "unit": "writing artifact/task", "data_status": "not collected; rubric pending", "analysis": "blind-rated writing quality; task completion; help-mode selection; interaction turns/time if retained"},
        {"table_id": "T5", "title": "2x2 factorial model", "columns": "outcome; term (role; affect; role_x_affect); estimate; SE; CI95_low; CI95_high; p_value; effect_size; model_specification; random_effects", "unit": "participant/task, repeated structure to decide", "data_status": "no fitted model", "analysis": "test main effects and interaction; define participant/task random effects before collection"},
        {"table_id": "T6", "title": "Robustness and subgroup checks", "columns": "outcome; subgroup_or_sensitivity; n; estimate; CI95_low; CI95_high; multiplicity_rule", "unit": "participant/task", "data_status": "not planned/finalized", "analysis": "only include preregistered language, task, experience or exclusion analyses"},
    ]
    write_csv(OUT / "taffc_table_schemas.csv", schemas)
    write_csv(OUT / "taffc_user_study_long_template.csv", [], [
        "participant_id", "task_id", "condition_id", "cognition_role", "affect_adaptation",
        "measure_id", "measure_value", "measurement_time", "rater_id", "missing_reason",
    ])

    # Archive all structured numeric fields and all metrics.json values in the plot table.
    # These rows are not filtered by desirability or judged validity; the source path remains attached.
    for row in archived_metrics:
        add("local_metrics_archive", row["experiment_root"], row["subgroup"], row["metric"],
            row["value"], "raw_count_or_numeric_value", row["source_file"], "metrics_json",
            row["status"] or "status_not_recorded", row["taffc_use"], row["metric_note"],
            n_answers=row["n_answers"], operation=row["operation"], condition=row["condition"],
            split=row["split"])
    # Export one JSON bundle mirroring the key CSV datasets and their caveats.
    bundle = {
        "created_from": "all currently readable local project result files, reports, metrics JSONs, and structured numeric result fields",
        "taffc_direct_user_study_results": None,
        "interpretation": "All discovered results are retained regardless of direction or concerns about ideas, data, or methods. Relevance, status, provenance, and limitations are recorded separately.",
        "datasets": {
            "cluster_stability": stability_rows,
            "cluster_k_selection": k_rows,
            "classifier_comparison": classifier_rows,
            "classifier_per_class": per_class,
            "source_holdout": source_rows,
            "source_exposure_matched": exposure_rows,
            "deepseek_review_status_counts": rating_rows,
            "all_metrics_long": archived_metrics,
            "final_test_conditions_wide": final_test_wide,
            "final_test_metrics_long": final_test_long,
            "final_test_contrasts": final_test_contrasts,
            "experiment_root_inventory": run_inventory,
            "experiment_inventory": inventory,
            "taffc_table_schemas": schemas,
        },
    }
    write_json(OUT / "taffc_plot_data.json", bundle)
    write_csv(OUT / "plot_data_long.csv", plot)

    readme = """# TAFFC 结果盘点与绘图数据（2026-11-26）

## 先看结论

当前 TAFFC 稿件是“人机共写中的认知角色 × 情感适配”2×2 用户研究方案。稿件明确记录：**该用户研究尚无实验结果**。因此，现有项目中没有能直接支撑 TAFFC 用户体验、情感适切性、信任、满意度或交互效应的实测数据。

我没有因为思路、数据或方法可能有问题而删掉结果。文件索引覆盖本地实验和图形目录中的全部工件；数值字段导出覆盖结果型 JSON 中可解析的数值标量；Markdown 表格另行拆行保留。实验方向、方法状态和 TAFFC 适用性分开记录，失败、部分完成或有争议的结果仍留在数据包中。

本包只盘点当前本地可读取的 `outputs/`、`docs/research/` 和 `paper/outline/` 文件，不推断未同步的云端内容。凡来源标为 `reported_markdown` 的值来自保留报告；`summary_json` 和 `metrics_json` 来源可在本地文件复核。窗口级聚类数值仍保留，但其统计独立单位应按回答/材料组理解。

## 数据提取定义

1. 对文件名含 `summary`、`metrics`、`result`、`audit`、`comparison` 或 `diagnostic` 的结果型 JSON 递归遍历对象和数组。每个数值叶子写为一行：`(实验根目录, 源文件, JSON 路径, 数值)`。数组下标从 0 开始；不重新计算比例、不按结果方向筛选。
2. 对每个 `metrics.json`，把每个 subgroup 的每个数值字段写成一行，同时保留 operation、condition、split、subgroup、n 和状态。不推断指标分母。若要计算率，需先依照源合同确定正确分母。
3. 对研究 Markdown 中的 pipe 表格，保留源文件、原表头、单元格和原始行；不改写表格内容。
4. TAFFC 适用性字段不参与保留筛选。方法、数据或结果质量存在争议，只影响解释，不触发删除。

## 文件

- `experiment_inventory.csv`：当前主要实验、状态、头条结果和 TAFFC 适用位置。
- `experiment_root_inventory.csv`：本地 18 个实验根目录的工件数量清单。
- `result_artifact_index.csv`：实验、图形和研究报告的逐文件索引，包含数据、日志、数组及报告。
- `structured_json_numeric_fields.csv`：结果型 JSON 中的全部数值字段长表，含 JSON 路径及原始来源。
- `all_metrics_long.csv`：每个本地 `metrics.json` 中每个 subgroup 数值字段一行，含功能、条件、split、样本数和状态。
- `final_test_conditions_wide.csv`：四功能大规模 final-test 各方法、各子组的原始通过数/格式数及对应分母、成本和限制。
- `final_test_metrics_long.csv`：同一 final-test 的绘图长格式；计数型 proxy/格式字段另附 numerator、denominator 和透明计算的比例。
- `final_test_contrasts.csv`：final-test 中预先保存的配对差值、bootstrap 区间和 McNemar 检验原始字段，不重算配对结果。
- `markdown_result_tables.csv`：研究 Markdown 的结果表格原始行及表头。
- `plot_data_long.csv`：清理后的绘图长表，包含手工摘录报告指标及所有 `metrics.json` 指标。按 `study`、`experiment`、`operation`、`condition`、`subgroup`、`metric` 筛选。
- `taffc_plot_data.json`：同一证据的结构化 JSON 包，附限制和数据来源。
- `cluster_k_selection.csv`、`cluster_stability.csv`：匿名结构的 K 选择及五个初始化之间的稳定性。
- `classifier_comparison.csv`、`classifier_per_class.csv`、`classifier_confusion_matrix_long.csv`：弱标签回答分类器指标。
- `source_holdout.csv`、`source_exposure_matched.csv`：留源与来源暴露对照。
- `deepseek_review_status_counts.csv`：六项评阅状态频数；这些不是准确率。
- `taffc_table_schemas.csv`：TAFFC 用户研究表和可选技术结果表的表头；所有数据状态均标明。
- `taffc_user_study_long_template.csv`：长格式空表头，**没有填入虚构用户数据**。
- `scripts/build_taffc_results_package.py`：本包生成脚本。

## 推荐图

1. `cluster_k_selection.csv`：K 对 median ARI 的点图；轮廓系数可放第二面板。注释 ARI 门槛事后由 0.7 调到 0.6，初始 K 搜索的结果没有任何 K 达到 0.7。
2. `classifier_comparison.csv`：Accuracy 与 Macro-F1 分组柱图；ECE、Brier 单独画且注明越低越好。样本是回答级弱标签，不能命名为任务能力得分。
3. `source_holdout.csv` 和 `source_exposure_matched.csv`：按来源连接 source-seen 与 source-held-out/暴露条件的点图。单一来源子集只有一种功能，且监督留源是 transductive；应作为来源/任务混杂诊断。
4. `deepseek_review_status_counts.csv`：按评分项画 pass/fail/uncertain/not-applicable 堆叠条形图，标题应写“评阅流程状态”，不能写“模型质量”。
5. TAFFC 用户研究数据产生后，按 `taffc_user_study_long_template.csv` 整理；当前没有可画的用户结果。
6. `final_test_metrics_long.csv` 与 `final_test_contrasts.csv` 适合对比绘图；`plot_data_long.csv` 与 `all_metrics_long.csv` 可用于跨试验筛选；`structured_json_numeric_fields.csv` 是更宽的完整数值归档，包含配置、诊断和数组字段，需按 `json_path` 挑选指标后再画。
7. 如 TAFFC 需要说明角色/功能系统具备基本技术能力，可把四功能 final-test 作为独立的系统验证表或补充材料，并显著标注 proxy 与数据限制。不能把它作为认知角色×情感适配的用户研究结果，也不要与用户量表分数合并。

## 数值解释边界

- `accuracy`、`F1` 衡量的是回答级弱标签功能分类；14/14 个 task family 只对应单一功能标签。
- ARI 和 silhouette 衡量匿名结构候选的一致性/几何分离，不是功能正确率。
- `reference_token_mean_NLL`/PPL 是对一个参考文本的拟合，不等同自由回答质量或像人程度。
- AI 评阅的状态计数混合模型判断、合同分歧、引用校验和复核结果；不可当作 gold labels。
- `TAFFC` 表格模板中的数据栏是待采集设计，不是已完成实验。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(f"Wrote {OUT}")
    print(f"plot rows: {len(plot)}")
    print(f"bundle datasets: {len(bundle['datasets'])}")
    print(f"indexed artifacts: {len(artifacts)}")
    print(f"numeric JSON fields: {len(numeric_json_rows)}")
    print(f"metrics long rows: {len(archived_metrics)}")
    print(f"final-test condition rows: {len(final_test_wide)}")
    print(f"final-test contrast rows: {len(final_test_contrasts)}")


if __name__ == "__main__":
    main()
