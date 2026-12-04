#!/usr/bin/env python3
"""Inspect same-step sample directions and one example's output-role directions."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
deps = ROOT / 'tmp/function_distribution_local_deps_v0_1'
if deps.exists():
    sys.path.insert(0, str(deps))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
import numpy as np

SOURCE = ROOT / 'outputs/experiments/research_reset_v0_1/online_gradient_tsne_v0_1'
DEST = ROOT / 'outputs/figures/training_gradient_distribution_v0_1/direction'
OPS = ('produce', 'judge', 'choose', 'change')
OP_LABELS = ('生成', '核对', '选择', '修改')
ROLE_KEYS = ('conclusion_label', 'evidence_locator', 'evidence_value',
             'reason_text_candidate', 'output_format', 'item_id')
ROLE_LABELS = ('结论', '证据位置', '证据值', '理由', '格式', '条目编号')
EXAMPLE = 523


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line]


def main():
    summary = json.loads((SOURCE / 'summary.json').read_text(encoding='utf8'))
    names = ('samples.jsonl', 'output_role_spans.jsonl', 'gradient_countsketch_float32.npy',
             'output_role_gradient_countsketch_float32.npy')
    for name in names:
        if sha(SOURCE / name) != summary['file_sha256'][name]:
            raise ValueError('source checksum mismatch: ' + name)
    if DEST.exists():
        raise FileExistsError(DEST)
    samples = read_jsonl(SOURCE / 'samples.jsonl')
    roles = read_jsonl(SOURCE / 'output_role_spans.jsonl')
    full = np.load(SOURCE / 'gradient_countsketch_float32.npy', allow_pickle=False)
    span = np.load(SOURCE / 'output_role_gradient_countsketch_float32.npy', allow_pickle=False)
    if [row['sample_index'] for row in samples] != list(range(1024)):
        raise ValueError('unexpected sample order')
    if full.shape != (1024, 1024) or span.shape != (len(roles), 1024):
        raise ValueError('unexpected sketch shape')
    full = full / np.linalg.norm(full, axis=1, keepdims=True)

    steps = defaultdict(list)
    for row in samples:
        steps[row['step_before_update']].append(row)
    matrix = np.zeros((4, 4), dtype=np.float64)
    counts = np.zeros((4, 4), dtype=np.int64)
    quartiles = {}
    for i, left in enumerate(OPS):
        for j, right in enumerate(OPS):
            values = []
            for rows in steps.values():
                a = [row['sample_index'] for row in rows if row['operation'] == left]
                b = [row['sample_index'] for row in rows if row['operation'] == right]
                if len(a) != 2 or len(b) != 2:
                    raise ValueError('unexpected per-step operation count')
                if i == j:
                    values.append(float(full[a[0]] @ full[a[1]]))
                else:
                    values.extend(float(full[u] @ full[v]) for u in a for v in b)
            matrix[i, j] = np.median(values)
            counts[i, j] = len(values)
            quartiles[left + '/' + right] = np.quantile(values, [0.25, 0.5, 0.75]).tolist()

    by_role = {row['output_role']: row for row in roles if row['sample_index'] == EXAMPLE}
    if not set(ROLE_KEYS).issubset(by_role):
        raise ValueError('example lacks a required role')
    selected = [by_role[key] for key in ROLE_KEYS]
    vectors = span[[row['span_index'] for row in selected]]
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    role_cosines = vectors @ vectors.T
    role_display = role_cosines.copy()
    np.fill_diagonal(role_display, np.nan)

    font_manager.findfont(font_manager.FontProperties(family='Microsoft YaHei'), fallback_to_default=False)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei'],
                         'font.size': 10, 'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e7e7e7')
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.4))
    fig.subplots_adjust(left=.09, right=.94, top=.72, bottom=.25, wspace=.50)
    fig.suptitle('训练梯度方向：同一步样本与单条回答片段', x=.075, y=.97, ha='left',
                 fontsize=17, fontweight='bold')
    fig.text(.075, .91, '使用 1,024 维梯度压缩向量的余弦相似度；记录于梯度裁剪与 AdamW 之前',
             fontsize=10, color='#555555')
    fig.text(.075, .875, '左图：同一步训练样本；右图：同一个 Judge 回答的输出角色。两图色标不同。',
             fontsize=10, color='#555555')

    left, right = axes
    image_left = left.imshow(matrix, cmap=cmap, norm=TwoSlopeNorm(vmin=-.10, vcenter=0, vmax=.10))
    left.set_xticks(range(4), OP_LABELS)
    left.set_yticks(range(4), OP_LABELS)
    left.set_title('A  不同功能的完整回答梯度', loc='left', fontweight='bold')
    left.set_xlabel('功能'); left.set_ylabel('功能')
    for i in range(4):
        for j in range(4):
            left.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=10,
                      color='white' if abs(matrix[i, j]) > .06 else '#111111')
    bar_left = fig.colorbar(image_left, ax=left, fraction=.046, pad=.04)
    bar_left.set_label('余弦中位数（色标 ±0.10）')
    left.text(0, -.19, '同功能：每格 128 对；跨功能：每格 512 对。\n对角线是两个不同样本，不是自相似。',
              transform=left.transAxes, fontsize=9, color='#555555', ha='left', va='top')

    image_right = right.imshow(role_display, cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
    right.set_xticks(range(len(ROLE_KEYS)), ROLE_LABELS, rotation=35, ha='right')
    right.set_yticks(range(len(ROLE_KEYS)), ROLE_LABELS)
    right.set_title('B  单条 Judge 回答的角色梯度', loc='left', fontweight='bold')
    for i in range(len(ROLE_KEYS)):
        for j in range(len(ROLE_KEYS)):
            text = '—' if i == j else f'{role_cosines[i, j]:.2f}'
            right.text(j, i, text, ha='center', va='center', fontsize=9, color='#111111')
    bar_right = fig.colorbar(image_right, ax=right, fraction=.046, pad=.04)
    bar_right.set_label('余弦（色标 ±1）')
    right.text(0, -.25, '角色来自自动候选标注，可能包含多个不连续片段；\n该条回答包含 4 个待核对陈述。',
               transform=right.transAxes, fontsize=9, color='#555555', ha='left', va='top')

    fig.text(.075, .105, '说明：1 表示方向相同，0 表示方向近似垂直，−1 表示方向相反。方向相似不等于训练有效。',
             fontsize=9, color='#555555')
    fig.text(.075, .065, '左图数值接近 0，压缩误差和模板、任务类型等混杂会影响判断；右图只是一个未经人工复核的例子。',
             fontsize=9, color='#555555')

    DEST.mkdir(parents=True)
    files = []
    for ext in ('png', 'pdf', 'svg'):
        path = DEST / f'fig05_gradient_direction_similarity.{ext}'
        fig.savefig(path, dpi=300 if ext == 'png' else None, bbox_inches='tight')
        files.append(path)
    plt.close(fig)
    result = {
        'scope': 'new short SFT; same-step sample pairs and one unreviewed Judge example',
        'source_summary_sha256': sha(SOURCE / 'summary.json'),
        'script_sha256': sha(Path(__file__)),
        'operations': OPS,
        'same_step_count': len(steps),
        'same_step_median_cosines': matrix.tolist(),
        'same_step_pair_counts': counts.tolist(),
        'same_step_quartiles': quartiles,
        'example': {
            'sample_index': EXAMPLE,
            'sample_id': samples[EXAMPLE]['sample_id'],
            'step_before_update': samples[EXAMPLE]['step_before_update'],
            'roles': [{key: row[key] for key in ('output_role', 'target_token_count', 'parameter_gradient_norm')}
                      for row in selected],
            'role_cosines': role_cosines.tolist(),
        },
        'files': {path.name: {'sha256': sha(path), 'bytes': path.stat().st_size} for path in files},
        'limitations': [
            'Cosines are estimated from CountSketch; exact pairwise role cosine error was not measured.',
            'Full-sample anchor cosine absolute error median is 0.0217 and p95 is 0.0622, not a guarantee for these pairs.',
            'Same-step gradients share the same model parameters but use different samples and stochastic dropout.',
            'Operations are confounded with task types, sources, templates, languages and answer formats.',
            'The example is unreviewed, uses grouped roles which may contain discontiguous spans, and is not representative.',
            'No generalization, causal, final test, separability, or performance conclusion follows.'
        ],
    }
    (DEST / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('COMPLETE', DEST)
    print('MATRIX', np.round(matrix, 3).tolist())


if __name__ == '__main__':
    main()
