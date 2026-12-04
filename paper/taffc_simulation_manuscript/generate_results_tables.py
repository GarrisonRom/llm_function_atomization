#!/usr/bin/env python3
"""Regenerate manuscript tables from the archived Round 8 evaluation CSVs."""

from __future__ import annotations

import csv
from pathlib import Path


PAPER_DIR = Path(__file__).resolve().parent
RUN_DIR = (
    PAPER_DIR.parent.parent
    / "simulations"
    / "taffc_cognitive_affect_v0_1"
    / "run_20261127_round8"
)
METRICS_PATH = RUN_DIR / "evaluation_metrics.csv"
PAIRS_PATH = RUN_DIR / "evaluation_macro_pairs.csv"
CALIBRATION_PATH = RUN_DIR / "calibration_rate.csv"

METHOD_ORDER = [
    "gated",
    "matched_global_gated",
    "matched_scene_gated",
    "ungated_same_params",  # duplicate alias of `signed`; show the algorithm once
    "matched_global_signed",
    "matched_scene_signed",
    "fixed",
    "kuremoto_adapted",
    "ucb1",
    "q_softmax",
]
METHOD_LABELS = {
    "gated": "Threshold-gated memory",
    "matched_global_gated": "Global-rate-matched fixed (gated)",
    "matched_scene_gated": "Scenario-rate-matched fixed (gated)",
    "ungated_same_params": "Signed dynamic ($\\tau=0$)",
    "matched_global_signed": "Global-rate-matched fixed (signed)",
    "matched_scene_signed": "Scenario-rate-matched fixed (signed)",
    "fixed": "Independently tuned fixed memory",
    "kuremoto_adapted": "Kuremoto-form adaptation",
    "ucb1": "Cue-conditioned UCB1",
    "q_softmax": "Tabular Q-softmax",
}
SCENARIO_ORDER = [
    "stationary_clean__ideal_correct",
    "stationary_clean__historical_sft_proxy",
    "stationary_noisy__ideal_correct",
    "stationary_noisy__historical_sft_proxy",
    "mid_episode_mapping_shift__ideal_correct",
    "mid_episode_mapping_shift__historical_sft_proxy",
    "mid_episode_shift_noisy__ideal_correct",
    "mid_episode_shift_noisy__historical_sft_proxy",
]
SCENARIO_LABELS = {
    "stationary_clean__ideal_correct": "Stationary, low noise; ideal",
    "stationary_clean__historical_sft_proxy": "Stationary, low noise; proxy",
    "stationary_noisy__ideal_correct": "Stationary, high noise; ideal",
    "stationary_noisy__historical_sft_proxy": "Stationary, high noise; proxy",
    "mid_episode_mapping_shift__ideal_correct": "Remapping, low noise; ideal",
    "mid_episode_mapping_shift__historical_sft_proxy": "Remapping, low noise; proxy",
    "mid_episode_shift_noisy__ideal_correct": "Remapping, high noise; ideal",
    "mid_episode_shift_noisy__historical_sft_proxy": "Remapping, high noise; proxy",
}
SCENARIO_FACTORS = {
    "stationary_clean__ideal_correct": ("Stationary", "Low ($p=0.82,\\nu=0.04$)", "Ideal"),
    "stationary_clean__historical_sft_proxy": ("Stationary", "Low ($p=0.82,\\nu=0.04$)", "Historical proxy"),
    "stationary_noisy__ideal_correct": ("Stationary", "High ($p=0.58,\\nu=0.12$)", "Ideal"),
    "stationary_noisy__historical_sft_proxy": ("Stationary", "High ($p=0.58,\\nu=0.12$)", "Historical proxy"),
    "mid_episode_mapping_shift__ideal_correct": ("Remapping at $t=60$", "Low ($p=0.82,\\nu=0.04$)", "Ideal"),
    "mid_episode_mapping_shift__historical_sft_proxy": ("Remapping at $t=60$", "Low ($p=0.82,\\nu=0.04$)", "Historical proxy"),
    "mid_episode_shift_noisy__ideal_correct": ("Remapping at $t=60$", "High ($p=0.58,\\nu=0.12$)", "Ideal"),
    "mid_episode_shift_noisy__historical_sft_proxy": ("Remapping at $t=60$", "High ($p=0.58,\\nu=0.12$)", "Historical proxy"),
}
OUTCOME_METRICS = [
    ("all_pass", "All P"),
    ("all_accuracy", "All A"),
    ("pre_pass", "Pre P"),
    ("pre_accuracy", "Pre A"),
    ("immediate_pass", "Imm. P"),
    ("immediate_accuracy", "Imm. A"),
    ("post_early_pass", "Early P"),
    ("post_early_accuracy", "Early A"),
    ("post_late_pass", "Late P"),
    ("post_late_accuracy", "Late A"),
]
DIAGNOSTIC_METRICS = ["mean_eta", "mean_abs_z"]
TEX_ESCAPE = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
}


def tex(text: str) -> str:
    # Preserve math fragments explicitly used in method labels.
    if text == METHOD_LABELS["ungated_same_params"]:
        return text
    return "".join(TEX_ESCAPE.get(char, char) for char in text)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def get_value(rows: list[dict[str, str]], scenario: str, method: str, metric: str) -> float | None:
    matches = [
        row
        for row in rows
        if row["scenario"] == scenario and row["method"] == method and row["metric"] == metric
    ]
    if not matches:
        return None
    value = float(matches[0]["mean"])
    return None if value != value else value


def fmt_percent(value: float | None) -> str:
    return "--" if value is None else f"{100 * value:.2f}"


def fmt_unit(value: float | None) -> str:
    return "--" if value is None else f"{value:.4f}"


def macro_value(rows: list[dict[str, str]], method: str, metric: str) -> float | None:
    values = [get_value(rows, scene, method, metric) for scene in SCENARIO_ORDER]
    present = [value for value in values if value is not None]
    return None if not present else sum(present) / len(present)


def contrast_cell(pair_lookup: dict[tuple[str, str], dict[str, str]], baseline: str, metric: str) -> str:
    row = pair_lookup.get((baseline, metric))
    if row is None:
        return "--"
    delta, low, high = (100 * float(row[key]) for key in ("difference", "ci_low", "ci_high"))
    return f"${delta:+.3f}\\;[{low:+.3f},{high:+.3f}]$"


def colored_header(cells: list[str]) -> str:
    """Render a navy table header using the manuscript's shared palette."""
    colored_cells = [r"\color{white}\textbf{" + cell + "}" for cell in cells]
    return r"\rowcolor{PaperNavy}" + " & ".join(colored_cells) + r" \\"


def colored_row(cells: list[str], row_index: int, highlight: bool = False) -> str:
    """Render alternating pale-blue rows, with pale gold for the focal row."""
    color = "PaperPaleGold" if highlight else ("PaperPaleBlue" if row_index % 2 == 0 else "white")
    return r"\rowcolor{" + color + "}" + " & ".join(cells) + r" \\"


def make_main_tables(
    metrics_rows: list[dict[str, str]],
    pair_rows: list[dict[str, str]],
    calibration_rows: list[dict[str, str]],
) -> str:
    pairs = {
        (row["baseline"], row["metric"]): row
        for row in pair_rows
        if row["candidate"] == "gated"
    }
    lines = [
        r"% Generated by generate_results_tables.py; do not hand-edit numeric cells.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Macro performance of every implemented policy. Each cell is the equally weighted mean across the eight synthetic conditions, in percent. The five column groups report the full episode and the prespecified time windows. Pass rate is the simulated outcome; action accuracy is reported separately.}",
        r"\label{tab:all-macro-metrics}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X*{10}{>{\centering\arraybackslash}p{0.46in}}@{}}",
        r"\toprule",
        r"\rowcolor{PaperPaleBlue}\multicolumn{1}{c}{} & \multicolumn{2}{c}{\textbf{Full episode}} & \multicolumn{2}{c}{\textbf{Pre-change}} & \multicolumn{2}{c}{\textbf{Immediate post-change}} & \multicolumn{2}{c}{\textbf{Early post-change}} & \multicolumn{2}{c}{\textbf{Late post-change}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        colored_header([
            "Policy", r"\shortstack{Pass\\rate}", r"\shortstack{Action\\accuracy}",
            r"\shortstack{Pass\\rate}", r"\shortstack{Action\\accuracy}",
            r"\shortstack{Pass\\rate}", r"\shortstack{Action\\accuracy}",
            r"\shortstack{Pass\\rate}", r"\shortstack{Action\\accuracy}",
            r"\shortstack{Pass\\rate}", r"\shortstack{Action\\accuracy}",
        ]),
        r"\midrule",
    ]
    method_groups = [
        ("Candidate mechanism", ["gated"]),
        ("Mechanism controls", [
            "matched_global_gated", "ungated_same_params", "matched_scene_gated",
            "matched_global_signed", "matched_scene_signed",
        ]),
        ("Fixed-rate and reward-learning references", [
            "fixed", "kuremoto_adapted", "ucb1", "q_softmax",
        ]),
    ]
    row_index = 0
    for group_index, (group_label, methods) in enumerate(method_groups):
        lines.append(r"\addlinespace[2pt]")
        lines.append(r"\multicolumn{11}{@{}l}{\textbf{\color{PaperNavy}" + group_label + "}} \\\\")
        for method in methods:
            cells = [
                fmt_percent(macro_value(metrics_rows, method, metric))
                for metric, _ in OUTCOME_METRICS
            ]
            highlight = method == "gated"
            lines.append(colored_row([tex(METHOD_LABELS[method]), *cells], row_index, highlight))
            row_index += 1
        if group_index < len(method_groups) - 1:
            lines.append(r"\addlinespace[1pt]")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table*}",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Mean update rates used to construct the fixed-rate controls, shown against the simulator factors. Rates are estimated on the independent calibration episodes (512 per condition).}",
            r"\label{tab:calibration-rates}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{p{3.0cm}p{4.0cm}p{2.5cm}rr}",
            r"\toprule",
            colored_header(["Mapping", "Cue reliability and redraw", "Outcome rule", r"\shortstack{Gated\\$\bar\eta_c$}", r"\shortstack{Signed\\$\bar\eta_c$}"]),
            r"\midrule",
        ]
    )
    for row_index, scene in enumerate(SCENARIO_ORDER):
        values = {
            row["method"]: float(row["mean_eta"])
            for row in calibration_rows
            if row["scenario"] == scene
        }
        mapping, cue, outcome = SCENARIO_FACTORS[scene]
        lines.append(colored_row([
            mapping, cue, outcome, f"{values['gated']:.6f}", f"{values['signed']:.6f}",
        ], row_index))
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Primary paired contrasts for the threshold gate. Entries are candidate-minus-comparator differences in percentage points with paired percentile 95\% bootstrap intervals (1,000 resamples).}",
            r"\label{tab:paired-baselines}",
            r"\small",
            r"\begin{tabular}{p{3.6cm}p{4.2cm}p{4.2cm}}",
            r"\toprule",
            colored_header(["Comparator", r"\shortstack{Simulated pass\\$\Delta$ pp [95\% CI]}", r"\shortstack{Action accuracy\\$\Delta$ pp [95\% CI]}"]),
            r"\midrule",
        ]
    )
    primary_contrasts = [
        "matched_global_gated", "matched_scene_gated",
        "ungated_same_params", "fixed",
    ]
    for row_index, method in enumerate(primary_contrasts):
        lines.append(colored_row([
            tex(METHOD_LABELS[method]),
            contrast_cell(pairs, method, "all_pass"),
            contrast_cell(pairs, method, "all_accuracy"),
        ], row_index, method == "matched_global_gated"))
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Mechanism-state diagnostics for policies that maintain the feedback memory and discrepancy states. $\bar\eta$ and $\overline{|Z|}$ are equally weighted means across the eight conditions; neither is a task-quality measure.}",
            r"\label{tab:mechanism-diagnostics}",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabularx}{0.72\textwidth}{@{}>{\raggedright\arraybackslash}Xrr@{}}",
            r"\toprule",
            colored_header(["Policy", r"$\bar\eta$", r"$\overline{|Z|}$"]),
            r"\midrule",
        ]
    )
    row_index = 0
    diagnostic_methods = [
        "gated", "matched_global_gated", "matched_scene_gated",
        "ungated_same_params", "matched_global_signed", "matched_scene_signed", "fixed",
    ]
    for method in diagnostic_methods:
        eta = macro_value(metrics_rows, method, "mean_eta")
        abs_z = macro_value(metrics_rows, method, "mean_abs_z")
        lines.append(colored_row([
            tex(METHOD_LABELS[method]),
            fmt_unit(eta),
            fmt_unit(abs_z),
        ], row_index, method == "gated"))
        row_index += 1
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def make_detail_tables(metrics_rows: list[dict[str, str]]) -> str:
    lines = [
        r"% Generated by generate_results_tables.py; do not hand-edit numeric cells.",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\setlength{\LTleft}{0pt}",
        r"\setlength{\LTright}{0pt}",
        r"\begin{longtable}{p{5.8cm}p{5.8cm}*{10}{r}}",
        r"\caption{Complete Round 8 task-outcome matrix by synthetic condition and implemented policy (percent). P denotes simulated pass; A denotes action accuracy. The interval labels follow the fixed step windows defined in the main text. Values are rounded for display; the source CSV contains exact means.}\label{tab:full-outcome-matrix}\\",
        r"\toprule",
        colored_header(["Synthetic condition", "Policy", "All P", "All A", "Pre P", "Pre A", "Imm. P", "Imm. A", "Early P", "Early A", "Late P", "Late A"]),
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{12}{c}{\tablename\ \thetable{} -- continued from previous page}\\",
        r"\toprule",
        colored_header(["Synthetic condition", "Policy", "All P", "All A", "Pre P", "Pre A", "Imm. P", "Imm. A", "Early P", "Early A", "Late P", "Late A"]),
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{12}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    row_index = 0
    for scene in SCENARIO_ORDER:
        for method in METHOD_ORDER:
            if method == "signed":
                continue
            cells = [
                fmt_percent(get_value(metrics_rows, scene, method, metric))
                for metric, _ in OUTCOME_METRICS
            ]
            lines.append(colored_row([
                tex(SCENARIO_LABELS[scene]),
                tex(METHOD_LABELS[method]),
                *cells,
            ], row_index, method == "gated" and scene == SCENARIO_ORDER[0]))
            row_index += 1
    lines.extend([r"\end{longtable}", r"\clearpage", "", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}", r"\setlength{\LTleft}{0pt}", r"\setlength{\LTright}{0pt}", r"\begin{longtable}{p{5.8cm}p{7.5cm}rr}"])
    lines.extend(
        [
            r"\caption{Complete mechanism-diagnostic matrix by synthetic condition and implemented policy. N/A means the policy has no update-rate or discrepancy state. Values are condition means; exact source values are retained in the CSV.}\label{tab:full-diagnostic-matrix}\\",
            r"\toprule",
            colored_header(["Synthetic condition", "Policy", r"Mean update rate $\eta$", r"Mean absolute discrepancy $|Z|$"]),
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{4}{c}{\tablename\ \thetable{} -- continued from previous page}\\",
            r"\toprule",
            colored_header(["Synthetic condition", "Policy", r"Mean update rate $\eta$", r"Mean absolute discrepancy $|Z|$"]),
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{4}{r}{Continued on next page}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
    )
    row_index = 0
    for scene in SCENARIO_ORDER:
        for method in METHOD_ORDER:
            if method == "signed":
                continue
            eta = get_value(metrics_rows, scene, method, "mean_eta")
            abs_z = get_value(metrics_rows, scene, method, "mean_abs_z")
            lines.append(colored_row([
                tex(SCENARIO_LABELS[scene]),
                tex(METHOD_LABELS[method]),
                "N/A" if eta is None else fmt_unit(eta),
                "N/A" if abs_z is None else fmt_unit(abs_z),
            ], row_index, method == "gated" and scene == SCENARIO_ORDER[0]))
            row_index += 1
    lines.extend([r"\end{longtable}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics_rows = read_rows(METRICS_PATH)
    pair_rows = read_rows(PAIRS_PATH)
    calibration_rows = read_rows(CALIBRATION_PATH)
    (PAPER_DIR / "round8_main_tables.tex").write_text(
        make_main_tables(metrics_rows, pair_rows, calibration_rows), encoding="utf-8"
    )
    (PAPER_DIR / "round8_detail_tables.tex").write_text(
        make_detail_tables(metrics_rows), encoding="utf-8"
    )
    print(f"Generated tables from {METRICS_PATH}")
    print(f"  {PAPER_DIR / 'round8_main_tables.tex'}")
    print(f"  {PAPER_DIR / 'round8_detail_tables.tex'}")


if __name__ == "__main__":
    main()
