#!/usr/bin/env python3
"""Plot complete fixed-checkpoint candidate gradients with shared train-only PCA."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import gaussian_filter

from pubfig_utils import apply_pubfig_style, save_figure

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
STYLE = Path(__file__).parent / 'STYLE_BRIEF.md'
DESTINATION = ROOT / 'outputs/figures/matched_gradient_observation_v1_1_rev1'
OPS = ('produce', 'judge', 'choose', 'change')
FAMILIES = ('reading_qa_exact_control', 'source_multiple_choice', 'synthetic_constraint_table',
            'synthetic_python_repair', 'chinese_counterfactual_edit')
FAMILY_LABELS = {'reading_qa_exact_control': 'Reading: literal matching',
                 'source_multiple_choice': 'Source multiple choice',
                 'synthetic_constraint_table': 'Synthetic constraint table',
                 'synthetic_python_repair': 'Synthetic Python repair',
                 'chinese_counterfactual_edit': 'Chinese exact editing'}
COLORS = {'produce': '#0072B2', 'judge': '#D55E00', 'choose': '#009E73', 'change': '#CC79A7'}
MARKERS = {'produce': 'o', 'judge': '^', 'choose': 's', 'change': 'x'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def train_pca(matrix, seed, components=2, oversamples=10, power_iterations=6):
    """Randomized centered PCA; denominator uses total centered variance."""
    if matrix.ndim != 2 or min(matrix.shape) <= components + oversamples:
        raise ValueError('insufficient data for randomized PCA')
    mean = np.mean(matrix, axis=0, dtype=np.float64).astype(np.float32)
    centered = matrix - mean
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((centered.shape[1], components + oversamples)).astype(np.float32)
    q, _ = np.linalg.qr(centered @ omega, mode='reduced')
    for _ in range(power_iterations):
        z, _ = np.linalg.qr(centered.T @ q, mode='reduced')
        q, _ = np.linalg.qr(centered @ z, mode='reduced')
    _, singular, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    basis = vt[:components].copy()
    # Fix the arbitrary SVD sign using the largest absolute loading in each axis.
    for row in basis:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    total = float(np.einsum('ij,ij->', centered, centered, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise ValueError('invalid total PCA variance')
    ratio = singular[:components].astype(np.float64) ** 2 / total
    return mean, basis, ratio


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    grad_manifest = base / 'gradients/manifest.json'
    analysis_path = base / 'analysis/summary.json'
    gradient = json.loads(grad_manifest.read_text(encoding='utf8'))
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    if (gradient['status'] != 'complete_unreviewed_gradient_observation'
            or analysis['gradient_manifest_sha256'] != sha(grad_manifest)
            or analysis['full_sketch_validation']['status'] != 'p95_error_at_most_0.05'):
        raise ValueError('complete gradients and adequate full-sketch calibration are required')
    partial = DESTINATION.with_name(DESTINATION.name + '.partial')
    if DESTINATION.exists() or partial.exists():
        raise FileExistsError(DESTINATION)
    if not STYLE.is_file():
        raise FileNotFoundError(STYLE)
    paths = sorted((base / 'gradients/groups').glob('*.npz'))
    if len(paths) != gradient['groups']:
        raise ValueError('gradient shard count mismatch')
    metadata, vectors, seen = [], [], set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes())
            values = archive['full_sketches']
            records = meta['records']
            if (meta['pair_id'] in seen or values.shape != (4, cfg['projection_dimensions'])
                    or tuple(row['operation'] for row in records) != OPS or not np.isfinite(values).all()):
                raise ValueError('invalid gradient shard')
            seen.add(meta['pair_id'])
            for i, row in enumerate(records):
                norm = float(np.linalg.norm(values[i]))
                if not np.isfinite(norm) or norm <= 1e-20:
                    continue
                metadata.append({'sample_id': row['sample_id'], 'pair_id': meta['pair_id'],
                                 'split': row['split'], 'family': row['task_family'],
                                 'operation': row['operation'], 'source': row['source_dataset'],
                                 'language': row['language']})
                vectors.append(values[i].astype(np.float32) / norm)
    if len(seen) != gradient['groups'] or len(metadata) != gradient['samples']:
        raise ValueError('zero gradients or incomplete candidate samples; inspect before plotting')
    train_index = np.asarray([i for i, item in enumerate(metadata) if item['split'] == 'candidate_train'])
    dev_index = np.asarray([i for i, item in enumerate(metadata) if item['split'] == 'candidate_validation'])
    if len(train_index) != 10000 or len(dev_index) != 2000:
        raise ValueError('unexpected train/development counts')
    matrix = np.stack(vectors)
    del vectors
    pca_mean, pca_components, ratio = train_pca(matrix[train_index], seed=20261119)
    train_xy = (matrix[train_index] - pca_mean) @ pca_components.T
    xy = (matrix[dev_index] - pca_mean) @ pca_components.T
    if not np.isfinite(train_xy).all() or not np.isfinite(xy).all() or not np.isfinite(ratio).all():
        raise ValueError('invalid projection')
    dev = [metadata[i] for i in dev_index]
    families = np.asarray([row['family'] for row in dev])
    operations = np.asarray([row['operation'] for row in dev])
    if set(families) != set(FAMILIES) or set(operations) != set(OPS):
        raise ValueError('unexpected plotting categories')
    partial.mkdir(parents=True)
    np.savez_compressed(partial / 'train_pca_basis.npz', mean=pca_mean, components=pca_components,
                        explained_variance_ratio=ratio)
    with (partial / 'development_projection.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row, point in zip(dev, xy, strict=True):
            stream.write(json.dumps({**row, 'pca1': float(point[0]), 'pca2': float(point[1])},
                                    ensure_ascii=False, separators=(',', ':')) + '\n')
    train = [metadata[i] for i in train_index]
    with (partial / 'training_projection.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row, point in zip(train, train_xy, strict=True):
            stream.write(json.dumps({**row, 'pca1': float(point[0]), 'pca2': float(point[1])},
                                    ensure_ascii=False, separators=(',', ':')) + '\n')

    apply_pubfig_style()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.dpi': 120})
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4), sharex=True, sharey=True)
    flat = axes.ravel()
    all_xy = np.concatenate((train_xy, xy), axis=0)
    margins = np.maximum((all_xy.max(axis=0) - all_xy.min(axis=0)) * .05, .01)
    xlim = (float(all_xy[:, 0].min() - margins[0]), float(all_xy[:, 0].max() + margins[0]))
    ylim = (float(all_xy[:, 1].min() - margins[1]), float(all_xy[:, 1].max() + margins[1]))
    for index, family in enumerate(FAMILIES):
        ax = flat[index]
        counts = []
        for op in OPS:
            mask = (families == family) & (operations == op)
            counts.append(f'{op[:3].title()}={int(mask.sum())}')
            ax.scatter(xy[mask, 0], xy[mask, 1], s=18, color=COLORS[op], marker=MARKERS[op],
                       alpha=.62, linewidths=.55 if op == 'change' else .15)
        ax.set_title(FAMILY_LABELS[family], loc='left', fontweight='bold', fontsize=10)
        ax.text(.02, .02, '  '.join(counts), transform=ax.transAxes, fontsize=8, va='bottom',
                bbox={'facecolor': 'white', 'alpha': .75, 'edgecolor': 'none'})
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(alpha=.16)
    legend_ax = flat[-1]
    legend_ax.axis('off')
    handles = [Line2D([0], [0], marker=MARKERS[op], color=COLORS[op], linestyle='',
                      markersize=7, label=op.title()) for op in OPS]
    legend_ax.legend(handles=handles, loc='upper left', frameon=False, title='Operation')
    legend_ax.text(.02, .55, f'Train: {len(train_index):,} task gradients\nDevelopment: {len(dev):,} task gradients\n'
                   f'PC1 + PC2: {100*sum(ratio):.1f}% of train variance\n'
                   'Single Q+V LoRA checkpoint\nCandidate references; no model update',
                   transform=legend_ax.transAxes, fontsize=9, va='top', linespacing=1.6)
    fig.supxlabel(f'PC1 of unit CountSketch gradients ({100*ratio[0]:.1f}% train variance)', fontsize=10)
    fig.supylabel(f'PC2 of unit CountSketch gradients ({100*ratio[1]:.1f}% train variance)', fontsize=10)
    fig.suptitle('Fixed-checkpoint target-loss gradient distribution by task family', fontsize=14, y=.99)
    fig.tight_layout(rect=(.02, .02, 1, .96))
    save_figure(fig, 'fig01_gradient_pca', partial, dpi=300)

    train_operations = np.asarray([row['operation'] for row in train])
    xedges, yedges = np.linspace(*xlim, 61), np.linspace(*ylim, 61)
    densities = {}
    for op in OPS:
        selected = train_xy[train_operations == op]
        hist, _, _ = np.histogram2d(selected[:, 0], selected[:, 1], bins=(xedges, yedges))
        if int(hist.sum()) != len(selected) or len(selected) != 2500:
            raise ValueError('density histogram sample count mismatch')
        smoothed = gaussian_filter(hist / len(selected), sigma=1.0, mode='reflect')
        densities[op] = smoothed / smoothed.sum()
    vmax = max(float(values.max()) for values in densities.values())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), sharex=True, sharey=True, constrained_layout=True)
    for ax, op in zip(axes.ravel(), OPS, strict=True):
        heat = ax.imshow(densities[op].T, extent=(*xlim, *ylim), origin='lower', aspect='auto',
                         cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_title(f'{op.title()} (n=2,500 train-candidate gradients)', loc='left', fontweight='bold')
        ax.set_xlabel(f'PC1 ({100*ratio[0]:.1f}% train variance)')
        ax.set_ylabel(f'PC2 ({100*ratio[1]:.1f}% train variance)')
    fig.colorbar(heat, ax=axes.ravel().tolist(), shrink=.77, label='Smoothed probability mass per 2D bin')
    fig.suptitle('Train-candidate gradients at a fixed checkpoint in the shared PCA projection\n'
                 '60 × 60 common bins; Gaussian smoothing σ = 1 bin', fontsize=13)
    save_figure(fig, 'fig02_training_gradient_density', partial, dpi=300)

    values = analysis['same_material_cosines_by_split_family_and_operation']
    lookup = {tuple(row['keys']): row for row in values}
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0), constrained_layout=True)
    for index, family in enumerate(FAMILIES):
        ax = axes.ravel()[index]
        matrix_cos = np.empty((4, 4), dtype=float)
        count = None
        for i, left in enumerate(OPS):
            for j, right in enumerate(OPS):
                row = lookup[('candidate_validation', family, left, right)]
                if count is None:
                    count = row['n']
                if row['n'] != count or count != 100:
                    raise ValueError('same-material matrix count mismatch')
                matrix_cos[i, j] = row['mean']
        image = ax.imshow(matrix_cos, cmap='RdBu_r', vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                val = matrix_cos[i, j]
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=9,
                        color='white' if abs(val) > .55 else 'black')
        ax.set_xticks(range(4), [x.title() for x in OPS], rotation=35, ha='right')
        ax.set_yticks(range(4), [x.title() for x in OPS])
        ax.set_title(FAMILY_LABELS[family] + f' (n={count} groups)', loc='left', fontsize=10, fontweight='bold')
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].text(.03, .78, 'Each cell: mean cosine across\nthe same 100 development materials.\n'
                          'Four operations share material but\nnot identical prompts or formats.\n'
                          'No independent model runs.', transform=axes.ravel()[-1].transAxes,
                          va='top', fontsize=9, linespacing=1.6)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.68, label='Mean cosine (CountSketch)')
    fig.suptitle('Within-material gradient similarity by task family', fontsize=14)
    save_figure(fig, 'fig03_same_material_cosine', partial, dpi=300)

    output_files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
                    for p in sorted(partial.iterdir()) if p.is_file()}
    report = {'status': 'complete_descriptive_not_causal', 'gradient_manifest_sha256': sha(grad_manifest),
              'analysis_sha256': sha(analysis_path), 'plot_script_sha256': sha(Path(__file__)),
              'style_brief_sha256': sha(STYLE), 'train_samples': len(train_index), 'dev_samples': len(dev),
              'gradient_projection': 'shared CountSketch, L2 normalization, PCA fitted on candidate_train',
              'pca_seed': 20261119, 'pca_explained_variance_ratio': [float(x) for x in ratio],
              'pca_algorithm': 'NumPy randomized SVD; 10 oversamples; 6 QR power iterations; '
                               'variance ratio relative to total centered training variance',
              'density': {'bins_per_axis': 60, 'gaussian_sigma_bins': 1.0,
                          'normalization': 'per-operation training histogram normalized to unit mass after smoothing',
                          'shared_color_vmax': vmax},
              'development_by_family_operation': [{'family': f, 'operation': op,
                   'samples': int(((families == f) & (operations == op)).sum())} for f in FAMILIES for op in OPS],
              'coordinate_bounds': {'x': list(xlim), 'y': list(ylim)}, 'files': output_files,
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Teacher-forced target loss at a single fixed checkpoint, not a reasoning trace.',
                              'Two PCA axes omit variance; separation or overlap is not proof of independence.',
                              'Source, instruction, output format, labels and language may confound operation.',
                              'Candidates and automatically generated labels remain unreviewed.',
                              'Full CountSketch calibration uses a limited anchor set.',
                              'No independent model runs and no final-test answers were read.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, DESTINATION)
    print('GRADIENT_FIGURES_COMPLETE', str(DESTINATION), json.dumps(report['pca_explained_variance_ratio']), flush=True)


if __name__ == '__main__':
    main()
