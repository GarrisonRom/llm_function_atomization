#!/usr/bin/env python3
"""Plot development gradient sketches and matched-pair distributions."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1'))
from pubfig_utils import apply_pubfig_style, save_figure

BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes'
PAIR_DIR = BASE / 'distribution_v1_1'
PCA_DIR = BASE / 'pca_projection_v1_1'
DEST = ROOT / 'outputs/figures/matched_dynamic_gradient_v1_1'
OPS = ('produce', 'judge', 'choose', 'change')
STAGES = (0, 313, 626)
COLORS = {'produce': '#0072B2', 'judge': '#D55E00', 'choose': '#009E73', 'change': '#CC79A7'}
MARKERS = {'produce': 'o', 'judge': '^', 'choose': 's', 'change': 'X'}
ROLE_LABEL = 'Candidate spans: answer / conclusion / decision / modified content'
FAMILIES = ('reading_qa_exact_control', 'source_multiple_choice', 'synthetic_constraint_table',
            'synthetic_python_repair', 'chinese_counterfactual_edit')
FAMILY_NAMES = {'reading_qa_exact_control': 'Reading exact match', 'source_multiple_choice': 'Source multiple choice',
                'synthetic_constraint_table': 'Synthetic constraint table', 'synthetic_python_repair': 'Synthetic Python repair',
                'chinese_counterfactual_edit': 'Chinese counterfactual edit'}
FAMILY_COLORS = dict(zip(FAMILIES, ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#444444')))
FAMILY_MARKERS = dict(zip(FAMILIES, ('o', '^', 's', 'D', 'X')))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def point_jitter(row):
    key = '|'.join((row['pair_id_a'], row['pair_id_b'], row['operation_a'], row['operation_b']))
    value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big') / (2**32 - 1)
    return (value - .5) * .26


def prepare():
    distribution = json.loads((PAIR_DIR / 'summary.json').read_text(encoding='utf8'))
    pca = json.loads((PCA_DIR / 'summary.json').read_text(encoding='utf8'))
    if (distribution['status'] != 'complete_descriptive_not_causal'
            or pca['status'] != 'complete_descriptive_not_causal'
            or distribution['pair_sha256'] != sha(PAIR_DIR / 'pairs.jsonl')
            or pca['source_distribution_sha256'] != sha(PAIR_DIR / 'summary.json')):
        raise ValueError('gradient provenance mismatch')
    if not (DEST / 'STYLE_BRIEF.md').is_file():
        raise ValueError('missing style brief')
    for kind in ('full', 'roles'):
        if distribution['joint_cross_adapter_calibration'][kind]['status'] != 'p95_error_at_most_0.05':
            raise ValueError('joint calibration unavailable')
        if any(distribution['calibration'][op][kind]['status'] != 'p95_error_at_most_0.05' for op in OPS):
            raise ValueError('operation calibration unavailable')
    pairs = read_jsonl(PAIR_DIR / 'pairs.jsonl')
    if len(pairs) != distribution['pairs']:
        raise ValueError('pair record count mismatch')
    projections = {}
    for kind in ('full', 'focus'):
        path = PCA_DIR / (kind + '_projection.jsonl')
        if sha(path) != pca['scopes'][kind]['projection_sha256']:
            raise ValueError('PCA projection hash mismatch')
        projections[kind] = read_jsonl(path)
        if sum(row['split'] == 'candidate_validation' for row in projections[kind]) != pca['scopes'][kind]['development_vectors']:
            raise ValueError('PCA development count mismatch')
    return distribution, pca, pairs, projections


def figure_pca(pca, projections):
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 8.2), sharex='row', sharey='row')
    fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.21, wspace=.13, hspace=.30)
    details = {}
    for row_ix, kind in enumerate(('full', 'focus')):
        scope = pca['scopes'][kind]
        ratios = scope['train_explained_variance_ratio']
        points = [r for r in projections[kind] if r['split'] == 'candidate_validation']
        xy = np.asarray([(r['pca1'], r['pca2']) for r in points], dtype=float)
        if not np.isfinite(xy).all():
            raise ValueError('invalid PCA coordinates')
        lower, upper = xy.min(axis=0), xy.max(axis=0)
        margin = np.maximum((upper - lower) * .06, .01)
        details[kind] = {'variance_ratio': ratios, 'development_vectors': len(points), 'panels': {}}
        for col_ix, stage in enumerate(STAGES):
            ax = axes[row_ix, col_ix]
            stage_points = [r for r in points if r['stage'] == stage]
            counts = Counter(r['operation'] for r in stage_points)
            for op in OPS:
                subset = [r for r in stage_points if r['operation'] == op]
                ax.scatter([r['pca1'] for r in subset], [r['pca2'] for r in subset],
                           c=COLORS[op], marker=MARKERS[op], s=21, alpha=.67, linewidths=.25,
                           edgecolors='white', label=op.capitalize())
            ax.set_xlim(lower[0] - margin[0], upper[0] + margin[0])
            ax.set_ylim(lower[1] - margin[1], upper[1] + margin[1])
            ax.axhline(0, color='#C7CCD1', linewidth=.5, zorder=0)
            ax.axvline(0, color='#C7CCD1', linewidth=.5, zorder=0)
            ax.grid(color='#E8E9EA', linewidth=.45)
            if row_ix == 0:
                ax.set_title(('Initial, step 0', 'After 313 updates', 'After 626 updates')[col_ix], fontweight='bold')
            ax.text(.02, .04, f'n={len(stage_points)}', transform=ax.transAxes, fontsize=8,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .78})
            ax.set_xlabel(f'PC1 ({100*ratios[0]:.1f}% train variance)')
            if col_ix == 0:
                label = 'Whole output' if kind == 'full' else 'Candidate span'
                ax.set_ylabel(f'{label}\nPC2 ({100*ratios[1]:.1f}% train variance)')
            details[kind]['panels'][str(stage)] = dict(counts)
    handles = [Line2D([0], [0], marker=MARKERS[op], color=COLORS[op], linestyle='',
                      markersize=6, label=op.capitalize()) for op in OPS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .905), ncol=4, frameon=False)
    fig.suptitle('Checkpoint probe gradients: two-dimensional view', fontsize=14, fontweight='bold', y=.98)
    fig.text(.5, .125, 'Each dot: one development task gradient. Unit-normalized 4,096-D sketches; '
             'PCA fitted on training probes across stages.', ha='center', fontsize=8.5)
    fig.text(.5, .085, 'Later stages use independently trained adapters; the first two PCs jointly retain '
             f'{100*sum(pca["scopes"]["full"]["train_explained_variance_ratio"]):.1f}% (whole) and '
             f'{100*sum(pca["scopes"]["focus"]["train_explained_variance_ratio"]):.1f}% (span) of train variance.',
             ha='center', fontsize=8.5)
    fig.text(.5, .045, ROLE_LABEL + '  |  Change span unavailable for 5 materials per stage.', ha='center', fontsize=8)
    return save_figure(fig, 'fig01_checkpoint_pca', DEST, dpi=300), details


def figure_within(pairs):
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.6), sharey=True)
    fig.subplots_adjust(left=.075, right=.99, top=.87, bottom=.23, wspace=.13, hspace=.3)
    details = {}
    for row_ix, kind in enumerate(('full', 'focus')):
        for col_ix, stage in enumerate(STAGES):
            ax = axes[row_ix, col_ix]
            group_stats = {}
            for ix, op in enumerate(OPS):
                subset = [r for r in pairs if r['split'] == 'candidate_validation' and r['stage'] == stage
                          and r['relation'] == 'same_operation_different_material' and r['operation_a'] == op]
                valid = [r for r in subset if r[kind + '_status'] == 'ok']
                values = np.asarray([r[kind + '_cosine'] for r in valid], dtype=float)
                if not len(values) or not np.isfinite(values).all() or np.any(np.abs(values) > 1.000001):
                    raise ValueError('invalid within-operation values')
                p05, p25, med, p75, p95 = np.quantile(values, [.05, .25, .5, .75, .95])
                ax.scatter([ix + point_jitter(r) for r in valid], values, s=12, marker=MARKERS[op],
                           color=COLORS[op], alpha=.43, linewidths=.15, zorder=2)
                ax.vlines(ix + .20, p05, p95, color='#3D454D', linewidth=1, zorder=3)
                ax.vlines(ix + .20, p25, p75, color=COLORS[op], linewidth=5, zorder=3)
                ax.hlines(med, ix + .115, ix + .285, color='#252B30', linewidth=1.9, zorder=4)
                group_stats[op] = {'n': len(values), 'possible_pairs': len(subset), 'median': float(med),
                                   'p05': float(p05), 'p25': float(p25), 'p75': float(p75), 'p95': float(p95)}
            ax.set_xlim(-.48, 3.48)
            ax.set_ylim(-1.03, 1.03)
            ax.set_yticks([-1, -.5, 0, .5, 1])
            ax.axhline(0, color='#7A8188', linewidth=.8)
            ax.grid(axis='y', color='#E3E6E8', linewidth=.6)
            ax.set_xticks(range(4), [f'{op.capitalize()}\n(n={group_stats[op]["n"]})' for op in OPS], fontsize=8)
            if col_ix == 0:
                ax.set_ylabel(('Whole output' if kind == 'full' else 'Candidate span') + '\nGradient cosine')
            if row_ix == 0:
                ax.set_title(('Initial, step 0', 'After 313 updates', 'After 626 updates')[col_ix], fontweight='bold')
            details[f'{kind}_{stage}'] = group_stats
    fig.suptitle('Same operation, different materials: gradient direction similarity', fontsize=13.5,
                 fontweight='bold', y=.975)
    fig.text(.5, .145, 'Points: valid matched material pairs. Thin line: 5th–95th percentiles; '
             'thick line: 25th–75th; black dash: median.', ha='center', fontsize=8.5)
    fig.text(.5, .108, 'Matched within task family, source and language; pairs reuse materials and are not independent.',
             ha='center', fontsize=8.5)
    fig.text(.5, .071, ROLE_LABEL + '  |  Candidate references and spans are not fully reviewed.', ha='center', fontsize=8.2)
    fig.text(.5, .034, 'Later checkpoints are different adapter states. Percentile ranges are descriptive, not confidence intervals.',
             ha='center', fontsize=8.2)
    return save_figure(fig, 'fig02_within_operation_cosines', DEST, dpi=300), details


def figure_cross(pairs):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.6))
    fig.subplots_adjust(left=.08, right=.88, top=.86, bottom=.24, wspace=.26, hspace=.35)
    norm = TwoSlopeNorm(vmin=-.25, vcenter=0, vmax=.25)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#EEEEEE')
    details, image = {}, None
    for row_ix, kind in enumerate(('full', 'focus')):
        for col_ix, stage in enumerate(STAGES):
            matrix = np.full((4, 4), np.nan)
            group_stats = {}
            for i, a in enumerate(OPS):
                for j in range(i + 1, len(OPS)):
                    b = OPS[j]
                    selected = [r for r in pairs if r['split'] == 'candidate_validation' and r['stage'] == stage
                                and r['relation'] == 'different_operation_same_material'
                                and r['operation_a'] == a and r['operation_b'] == b]
                    values = np.asarray([r[kind + '_cosine'] for r in selected if r[kind + '_status'] == 'ok'])
                    if not len(values) or not np.isfinite(values).all():
                        raise ValueError('invalid cross-operation values')
                    median = float(np.median(values))
                    if not -.25 <= median <= .25:
                        raise ValueError('median outside documented heatmap scale')
                    matrix[i, j] = matrix[j, i] = median
                    group_stats[f'{a}_{b}'] = {'n': len(values), 'possible_pairs': len(selected), 'median': median}
            ax = axes[row_ix, col_ix]
            image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, interpolation='none', aspect='equal')
            for i in range(4):
                for j in range(4):
                    if i == j:
                        ax.text(j, i, '—', ha='center', va='center', color='#777777', fontsize=12)
                    else:
                        key = f'{OPS[min(i,j)]}_{OPS[max(i,j)]}'
                        n = group_stats[key]['n']
                        ax.text(j, i, f'{matrix[i,j]:.2f}\nn={n}', ha='center', va='center', fontsize=8,
                                color='white' if abs(matrix[i,j]) > .14 else '#222222')
            ax.set_xticks(range(4), [op.capitalize() for op in OPS], rotation=35, ha='right', fontsize=8)
            ax.set_yticks(range(4), [op.capitalize() for op in OPS], fontsize=8)
            ax.tick_params(length=0)
            if col_ix == 0:
                ax.set_ylabel('Whole output' if kind == 'full' else 'Candidate span', fontweight='bold')
            if row_ix == 0:
                ax.set_title(('Initial, step 0', 'After 313 updates', 'After 626 updates')[col_ix], fontweight='bold')
            details[f'{kind}_{stage}'] = group_stats
    cax = fig.add_axes([.90, .32, .017, .44])
    cb = fig.colorbar(image, cax=cax, ticks=[-.25, 0, .25])
    cb.set_label('Median cosine (display range ±0.25)')
    fig.suptitle('Different operations on the same material', fontsize=13.5, fontweight='bold', y=.97)
    fig.text(.5, .145, 'Each cell: median of paired development gradients; n = valid pairs. '
             'Symmetric cells repeat the same pairs.', ha='center', fontsize=8.5)
    fig.text(.5, .108, 'Step 0 shares an initial adapter; later columns compare gradients at different adapter states.',
             ha='center', fontsize=8.5)
    fig.text(.5, .071, ROLE_LABEL + '  |  Missing or zero spans are omitted.', ha='center', fontsize=8.2)
    fig.text(.5, .034, 'Ranges of cosine values are not uncertainty intervals; different output formats may affect direction.',
             ha='center', fontsize=8.2)
    return save_figure(fig, 'fig03_cross_operation_cosines', DEST, dpi=300), details


def figure_family(pca, projections):
    """Show the identical initial points grouped by operation and by family."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex='row', sharey='row')
    fig.subplots_adjust(left=.08, right=.71, top=.865, bottom=.19, wspace=.22, hspace=.33)
    details = {}
    for row_ix, kind in enumerate(('full', 'focus')):
        points = [r for r in projections[kind] if r['split'] == 'candidate_validation' and r['stage'] == 0]
        xy = np.asarray([(r['pca1'], r['pca2']) for r in points], dtype=float)
        lower, upper = xy.min(axis=0), xy.max(axis=0)
        margin = np.maximum((upper - lower) * .06, .01)
        ratios = pca['scopes'][kind]['train_explained_variance_ratio']
        details[kind] = {'n': len(points), 'by_operation': dict(Counter(r['operation'] for r in points)),
                         'by_family': dict(Counter(r['task_family'] for r in points)),
                         'variance_ratio': ratios}
        for col_ix, (field, categories, colors, markers) in enumerate((
                ('operation', OPS, COLORS, MARKERS), ('task_family', FAMILIES, FAMILY_COLORS, FAMILY_MARKERS))):
            ax = axes[row_ix, col_ix]
            for category in categories:
                selected = [r for r in points if r[field] == category]
                ax.scatter([r['pca1'] for r in selected], [r['pca2'] for r in selected],
                           marker=markers[category], color=colors[category], s=24, alpha=.72,
                           edgecolors='white', linewidths=.25)
            ax.set_xlim(lower[0] - margin[0], upper[0] + margin[0])
            ax.set_ylim(lower[1] - margin[1], upper[1] + margin[1])
            ax.grid(color='#E8E9EA', linewidth=.5)
            ax.axhline(0, color='#C7CCD1', linewidth=.5)
            ax.axvline(0, color='#C7CCD1', linewidth=.5)
            ax.text(.02, .04, f'n={len(points)}', transform=ax.transAxes, fontsize=8,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8})
            ax.set_xlabel(f'PC1 ({100*ratios[0]:.1f}% train variance)')
            if col_ix == 0:
                ax.set_ylabel(('Whole output' if kind == 'full' else 'Candidate span')
                              + f'\nPC2 ({100*ratios[1]:.1f}% train variance)')
            if row_ix == 0:
                ax.set_title('Colored by operation' if col_ix == 0 else 'Colored by task family', fontweight='bold')
    op_handles = [Line2D([0], [0], marker=MARKERS[o], color=COLORS[o], linestyle='', markersize=6,
                         label=o.capitalize()) for o in OPS]
    family_handles = [Line2D([0], [0], marker=FAMILY_MARKERS[f], color=FAMILY_COLORS[f], linestyle='', markersize=6,
                             label=FAMILY_NAMES[f]) for f in FAMILIES]
    fig.legend(handles=op_handles, title='Operation', loc='upper left', bbox_to_anchor=(.75, .85), frameon=False)
    fig.legend(handles=family_handles, title='Task family', loc='upper left', bbox_to_anchor=(.75, .58), frameon=False)
    fig.suptitle('Same initial gradients, grouped in two different ways', fontsize=13.5, fontweight='bold', y=.975)
    fig.text(.5, .115, 'The two panels in each row contain the same development points; only their colors and markers change.',
             ha='center', fontsize=8.5)
    fig.text(.5, .08, 'PCA captures 9.4% (whole) and 8.7% (span) of training variance. Task family also mixes source, '
             'language and format.', ha='center', fontsize=8.3)
    fig.text(.5, .045, 'One initial Q+V LoRA state; normalized 4,096-D sketches. Family clustering alone does not identify '
             'a causal template effect.', ha='center', fontsize=8.3)
    return save_figure(fig, 'fig04_operation_vs_task_family', DEST, dpi=300), details


def main():
    distribution, pca, pairs, projections = prepare()
    apply_pubfig_style()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10.5,
                         'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
    all_outputs = []
    results = {}
    for name, fn in (('pca', lambda: figure_pca(pca, projections)),
                     ('within_operation', lambda: figure_within(pairs)),
                     ('cross_operation', lambda: figure_cross(pairs)),
                     ('operation_vs_family', lambda: figure_family(pca, projections))):
        outputs, detail = fn()
        all_outputs.extend(outputs)
        results[name] = detail
    manifest = {'status': 'complete_descriptive_not_causal', 'script_sha256': sha(Path(__file__)),
                'style_brief_sha256': sha(DEST / 'STYLE_BRIEF.md'),
                'pair_summary_sha256': sha(PAIR_DIR / 'summary.json'),
                'pair_data_sha256': sha(PAIR_DIR / 'pairs.jsonl'),
                'pca_summary_sha256': sha(PCA_DIR / 'summary.json'),
                'split': 'candidate_validation', 'stages': STAGES, 'seed_count': 1,
                'percentiles': 'empirical quantiles; not uncertainty estimates',
                'stats': results,
                'missing_partners': distribution['missing_partner'], 'pca_missing': pca['missing'],
                'outputs': [{'name': p.name, 'sha256': sha(p), 'bytes': p.stat().st_size} for p in all_outputs],
                'limitations': pca['limitations'] + distribution['limitations']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('DYNAMIC_FIGURES_COMPLETE', json.dumps({'outputs': [p.name for p in all_outputs]}))


if __name__ == '__main__':
    main()
