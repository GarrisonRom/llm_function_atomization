#!/usr/bin/env python3
"""Plot descriptive full/role counterbalanced gradient contrasts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pubfig_utils import apply_pubfig_style, save_figure

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_gradient_observation_v1_1/counterbalanced_observation_v1_1/analysis/paired_groups.jsonl'
DEST = ROOT / 'outputs/figures/matched_gradient_observation_v1_1_counterbalanced_v1_1_rev2'
FAMILIES = ('reading_qa_exact_control', 'synthetic_python_repair', 'chinese_counterfactual_edit')
LABELS = {'reading_qa_exact_control': 'Reading literal match',
          'synthetic_python_repair': 'Synthetic Python repair',
          'chinese_counterfactual_edit': 'Chinese counterfactual edit'}
METRICS = ('judge_valid_vs_invalid', 'choose_A_vs_B', 'original_alignment_minus_reversed_alignment')
METRIC_LABELS = {'judge_valid_vs_invalid': 'Judge\nvalid vs invalid',
                 'choose_A_vs_B': 'Choose\nA vs B',
                 'original_alignment_minus_reversed_alignment': 'Original − reversed\nalignment'}
COLORS = {'full_gradient': '#0072B2', 'candidate_label_role_gradient': '#D55E00'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    rows = [json.loads(line) for line in SOURCE.read_text(encoding='utf8').splitlines() if line]
    if len(rows) != 1800 or {row['split'] for row in rows} != {'candidate_train', 'candidate_validation'}:
        raise ValueError('unexpected paired result count')
    rows = [row for row in rows if row['split'] == 'candidate_validation']
    if len(rows) != 300 or {row['family'] for row in rows} != set(FAMILIES):
        raise ValueError('unexpected development paired result count')
    if DEST.exists() or DEST.with_name(DEST.name + '.partial').exists():
        raise FileExistsError(DEST)
    partial = DEST.with_name(DEST.name + '.partial'); partial.mkdir(parents=True)
    apply_pubfig_style()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.dpi': 120})
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.9), sharey=True, constrained_layout=True)
    summary = []
    for ax, family in zip(axes, FAMILIES, strict=True):
        family_rows = [row for row in rows if row['family'] == family]
        if len(family_rows) != 100:
            raise ValueError('family count mismatch')
        positions = np.arange(len(METRICS), dtype=float)
        for offset, scope in zip((-0.16, 0.16), ('full_gradient', 'candidate_label_role_gradient'), strict=True):
            values = []
            for metric in METRICS:
                arr = np.asarray([row[scope][metric] for row in family_rows if row[scope][metric] is not None], dtype=float)
                if len(arr) != 100 or not np.isfinite(arr).all():
                    raise ValueError('metric missing or non-finite')
                q05, q50, q95 = np.quantile(arr, [0.05, 0.5, 0.95])
                values.append((float(arr.mean()), float(q50), float(q05), float(q95)))
                summary.append({'family': family, 'scope': scope, 'metric': metric, 'n': len(arr),
                                'mean': float(arr.mean()), 'median': float(q50), 'p05': float(q05), 'p95': float(q95)})
            means = np.asarray([item[0] for item in values]); medians = np.asarray([item[1] for item in values])
            low = medians - np.asarray([item[2] for item in values]); high = np.asarray([item[3] for item in values]) - medians
            ax.errorbar(positions + offset, medians, yerr=np.vstack((low, high)), fmt='o', capsize=3,
                        color=COLORS[scope], label='Full answer' if scope == 'full_gradient' else 'Role span')
            ax.scatter(positions + offset, means, marker='x', s=32, color=COLORS[scope], linewidths=1.2)
        ax.axhline(0, color='#555555', linewidth=.8)
        ax.set_title(LABELS[family], loc='left', fontweight='bold', fontsize=10)
        ax.set_xticks(positions, [METRIC_LABELS[m] for m in METRICS], fontsize=8)
        ax.grid(axis='y', alpha=.18)
        ax.set_ylim(-1, 1)
    axes[0].set_ylabel('Cosine / paired alignment contrast')
    axes[-1].legend(frameon=False, loc='upper right')
    fig.suptitle('Counterbalanced Judge/Choose gradient contrasts at one fixed checkpoint', fontsize=13)
    fig.text(.5, -.035, 'Dots = median; x = mean; whiskers = 5th–95th percentile; 100 development materials per family', ha='center', fontsize=9)
    save_figure(fig, 'fig04_counterbalanced_contrasts', partial, dpi=300)
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in partial.iterdir() if p.is_file()}
    report = {'status': 'complete_descriptive_not_causal', 'source_sha256': sha(SOURCE), 'development_groups': len(rows),
              'files': files, 'summary': summary,
              'limitations': ['Paired views alter input and target fields together.', 'Automatic roles and references are not fully human-reviewed.',
                              'This is fixed-checkpoint teacher-forced gradient analysis, not training performance.',
                              'Whiskers are descriptive quantiles, not confidence intervals.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    partial.rename(DEST)
    print('COUNTERBALANCED_FIGURE_COMPLETE', DEST, flush=True)


if __name__ == '__main__':
    main()
