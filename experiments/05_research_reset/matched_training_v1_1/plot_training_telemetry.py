#!/usr/bin/env python3
"""Plot single-seed real training telemetry from a hash-checked local export."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1'))
from pubfig_utils import apply_pubfig_style, save_figure

SOURCE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/training_telemetry_analysis_v1_1/plot_input_v1_1.json'
DEST = ROOT / 'outputs/figures/matched_training_telemetry_v1_1'
OPS = ('produce', 'judge', 'choose', 'change')
COLORS = {'produce': '#0072B2', 'judge': '#D55E00', 'choose': '#009E73', 'change': '#CC79A7'}
LINESTYLES = {'produce': '-', 'judge': '--', 'choose': '-.', 'change': ':'}
FIELDS = ('preclip_gradient_l2', 'update_vs_negative_preclip_gradient_cosine', 'sample_mean_nll')
BLOCK = 32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blocks(values):
    return np.asarray([np.median(values[i:i + BLOCK]) for i in range(0, len(values), BLOCK)])


def main():
    data = json.loads(SOURCE.read_text(encoding='utf8'))
    if data.get('status') != 'completed_single_seed_training_telemetry_projection':
        raise ValueError('unexpected telemetry source')
    if set(data['operations']) != set(OPS) or not (DEST / 'STYLE_BRIEF.md').is_file():
        raise ValueError('missing operation or style brief')
    stem = 'fig01_training_gradient_update'
    targets = [DEST / (stem + suffix) for suffix in ('.png', '.pdf', '.svg')]
    if any(path.exists() for path in targets) or (DEST / 'manifest.json').exists():
        raise FileExistsError('existing figure retained')
    apply_pubfig_style()
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10.5,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 7.7), sharex=True, sharey='row', constrained_layout=True)
    metadata = {}
    for col, op in enumerate(OPS):
        records = data['operations'][op]['steps']
        if len(records) != 626 or [r['step'] for r in records] != list(range(1, 627)):
            raise ValueError('unexpected optimization steps: ' + op)
        steps = np.asarray([r['step'] for r in records])
        centers = np.asarray([np.mean(steps[i:i + BLOCK]) for i in range(0, len(steps), BLOCK)])
        metadata[op] = {'log_sha256': data['operations'][op]['log_sha256'], 'steps': len(records), 'fields': {}}
        for row, field in enumerate(FIELDS):
            values = np.asarray([r[field] for r in records], dtype=np.float64)
            if not np.isfinite(values).all() or (row != 1 and np.any(values <= 0)):
                raise ValueError('invalid plot data: ' + op + '/' + field)
            ax = axes[row, col]
            ax.scatter(steps, values, s=3.6, color=COLORS[op], alpha=.22, linewidths=0, rasterized=True)
            medians = blocks(values)
            ax.plot(centers, medians, color=COLORS[op], linestyle=LINESTYLES[op], linewidth=1.6,
                    zorder=3, solid_capstyle='round')
            ax.axvline(313, color='#777777', linestyle=(0, (2, 3)), linewidth=.8, zorder=1)
            ax.grid(axis='y', color='#DADDE1', linewidth=.5, alpha=.8)
            if row == 1:
                ax.axhline(0, color='#707070', linewidth=.7, zorder=1)
                ax.set_ylim(-.25, .85)
            else:
                ax.set_yscale('log')
            ax.set_xlim(1, 626)
            ax.set_xticks((1, 313, 626), labels=('1', '313', '626'))
            if row == 0:
                ax.set_title(op.capitalize(), fontweight='bold', color=COLORS[op], pad=8)
            if row == 2:
                ax.set_xlabel('Optimizer update')
            metadata[op]['fields'][field] = {'first': float(values[0]), 'last': float(values[-1]),
                                              'first_block_median': float(medians[0]),
                                              'last_block_median': float(medians[-1]),
                                              'last_block_n': len(values) % BLOCK or BLOCK}
    axes[0, 0].set_ylabel('Pre-clip gradient L2\n(log scale)')
    axes[1, 0].set_ylabel('Cosine: actual update\nvs. negative gradient')
    axes[2, 0].set_ylabel('Sample-mean target NLL\n(log scale)')
    fig.suptitle('Actual training gradients and AdamW updates', fontsize=13, fontweight='bold')
    fig.text(.5, -.015, 'Dots: optimizer steps  |  Lines: median of consecutive 32-step blocks  |  '
             'Dotted line: epoch boundary (313)  |  Qwen3-1.7B, Q+V LoRA, one seed',
             ha='center', va='top', fontsize=8.5)
    outputs = save_figure(fig, stem, DEST, dpi=300)
    manifest = {'status': 'complete_descriptive_not_causal', 'source_sha256': sha(SOURCE),
                'analysis_sha256': data['analysis_sha256'], 'script_sha256': sha(Path(__file__)),
                'style_brief_sha256': sha(DEST / 'STYLE_BRIEF.md'), 'block_size': BLOCK,
                'lines': 'median of consecutive nonoverlapping 32-step blocks; final block has 18 steps',
                'points': 'all optimizer steps per operation', 'epoch_boundary': 313, 'seed_count': 1,
                'fields': list(FIELDS), 'operation_values': metadata,
                'outputs': [{'name': p.name, 'sha256': sha(p), 'bytes': p.stat().st_size} for p in outputs],
                'limitations': ['Different operations use different tasks and independent adapters.',
                    'Real batch gradients contain dropout; they are not fixed-state sample or span gradients.',
                    'AdamW history, scaling, clipping and weight decay affect update direction.',
                    'Training loss is not task performance; no causal or across-seed claim is implied.']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('TRAINING_TELEMETRY_FIGURE_COMPLETE', json.dumps({'outputs': [p.name for p in outputs]}))


if __name__ == '__main__':
    main()
