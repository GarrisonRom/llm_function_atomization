#!/usr/bin/env python3
"""Analyze matched gate gradients with training-only reference directions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
L, C = 28, 6144
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('whole', 'span')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize(array):
    x = np.asarray(array, dtype=np.float32).reshape(4, -1)
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or not np.isfinite(norms).all() or np.any(norms <= 1e-20):
        return None
    return x / norms[:, None]


def cosine_rows(x, refs):
    norms = np.linalg.norm(refs, axis=1)
    if np.any(norms <= 1e-20) or not np.isfinite(norms).all():
        raise ValueError('a reference direction is zero or non-finite')
    return (x @ refs.T) / norms[None, :]


def read_shard(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].tobytes().decode('utf8'))
        if len(metadata) != 4 or tuple(row['operation'] for row in metadata) != OPS:
            raise ValueError('bad matched group metadata: ' + str(path))
        first = metadata[0]
        if any(row['pair_id'] != first['pair_id'] or row['split'] != first['split']
               or row['task_family'] != first['task_family'] for row in metadata):
            raise ValueError('inconsistent group metadata: ' + str(path))
        return metadata, {mode: normalize(archive[mode + '_gate']) for mode in MODES}


def make_masks(protos, seed):
    differences = protos - (protos.sum(axis=0, keepdims=True) - protos) / 3.0
    k = max(1, round(differences.shape[1] * 0.01))
    rng = np.random.default_rng(seed)
    masks = []
    for f in range(4):
        difference = differences[f]
        selected = np.argpartition(np.abs(difference), -k)[-k:]
        selected = selected[np.argsort(selected)]
        sign = np.where(difference[selected] >= 0, 1., -1.).astype(np.float32)
        selected_set = np.zeros(L * C, dtype=bool)
        selected_set[selected] = True
        layer_counts = np.bincount(selected // C, minlength=L)
        random_masks = []
        for _ in range(10):
            indices = []
            for layer, count in enumerate(layer_counts):
                if not count:
                    continue
                candidates = np.arange(layer * C, (layer + 1) * C)
                candidates = candidates[~selected_set[candidates]]
                if len(candidates) < count:
                    raise ValueError('not enough within-layer random positions')
                indices.extend(rng.choice(candidates, size=count, replace=False).tolist())
            indices = np.asarray(sorted(indices), dtype=np.int64)
            random_masks.append((indices, np.where(difference[indices] >= 0, 1., -1.).astype(np.float32)))
        masks.append((selected, sign, random_masks, layer_counts))
    return masks


def summarize_groups(records, metric, repeats=500):
    usable = [row for row in records if row.get(metric) is not None]
    if not usable:
        return {'n_materials': 0}
    # The source preparation selects distinct known material/source groups;
    # a union below also handles any connected groups retained in metadata.
    parent = list(range(len(usable)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    seen = {}
    for i, row in enumerate(usable):
        keys = ['material:' + row['material_sha256']] + [
            'source:' + json.dumps(key, ensure_ascii=False, sort_keys=True) for key in row['group_keys']]
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    clusters = defaultdict(list)
    for i, row in enumerate(usable):
        clusters[find(i)].append(float(row[metric]))
    values = np.asarray([float(row[metric]) for row in usable])
    cluster_values = [(sum(v), len(v)) for v in clusters.values()]
    rng = np.random.default_rng(20261119)
    bootstrap = []
    if len(cluster_values) > 1:
        for _ in range(repeats):
            draw = rng.integers(0, len(cluster_values), len(cluster_values))
            denominator = sum(cluster_values[i][1] for i in draw)
            bootstrap.append(sum(cluster_values[i][0] for i in draw) / denominator)
    return {'n_materials': len(usable), 'source_material_clusters': len(clusters),
            'mean': float(values.mean()), 'median': float(np.median(values)),
            'cluster_bootstrap_95pct': [float(x) for x in np.quantile(bootstrap, [.025, .975])] if bootstrap else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--tag', default='final')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.checkpoint not in [x['name'] for x in cfg['checkpoints']]:
        raise ValueError('unknown checkpoint')
    root = ROOT / cfg['output_directory']
    data_dir = root / 'shards' / args.checkpoint
    paths = sorted(data_dir.glob('*.npz'))
    expected = len(cfg['families']) * (cfg['train_groups_per_family'] + cfg['development_groups_per_family'])
    if not args.allow_partial and len(paths) != expected:
        raise ValueError(f'checkpoint not complete: {len(paths)}/{expected}')
    dest = root / 'analysis' / (args.checkpoint + '_' + args.tag)
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    families = cfg['families']
    sums = {mode: np.zeros((len(families), 4, L * C), dtype=np.float64) for mode in MODES}
    counts = {mode: Counter() for mode in MODES}
    dev_paths = []
    skipped = Counter()
    for index, path in enumerate(paths, 1):
        metadata, values = read_shard(path)
        first = metadata[0]
        family = first['task_family']
        if family not in families:
            raise ValueError('unexpected family')
        if first['split'] == 'candidate_validation':
            dev_paths.append(path)
            continue
        if first['split'] != 'candidate_train':
            raise ValueError('unexpected split')
        family_index = families.index(family)
        for mode, value in values.items():
            if value is None:
                skipped[(mode, 'train', family)] += 1
            else:
                sums[mode][family_index] += value
                counts[mode][family] += 1
        if index % 500 == 0:
            print('ANALYZE_TRAIN_PROGRESS', index, '/', len(paths), flush=True)
    for mode in MODES:
        if any(counts[mode][family] < (1 if args.allow_partial else 10) for family in families):
            raise ValueError('insufficient valid training samples per family: ' + mode + repr(counts[mode]))
    prototypes, masks = {}, {}
    for mode in MODES:
        per_family = np.stack([sums[mode][i] / counts[mode][family] for i, family in enumerate(families)])
        global_proto = per_family.mean(axis=0).astype(np.float32)
        held_proto = np.stack([np.delete(per_family, i, axis=0).mean(axis=0) for i in range(len(families))]).astype(np.float32)
        prototypes[mode] = (global_proto, held_proto)
        masks[mode] = make_masks(global_proto, 20261119 + (mode == 'span'))
        np.savez(partial / ('prototypes_' + mode + '.npz'), global_prototype=global_proto,
                 held_family_prototypes=held_proto, family_counts=np.asarray([counts[mode][f] for f in families]))
        np.savez(partial / ('selected_positions_' + mode + '.npz'),
                 indices=np.stack([item[0] for item in masks[mode]]),
                 signs=np.stack([item[1] for item in masks[mode]]),
                 layer_counts=np.stack([item[3] for item in masks[mode]]))
    records, matrix_sums, matrix_counts, layer_sums = [], {}, Counter(), {}
    for index, path in enumerate(dev_paths, 1):
        metadata, values = read_shard(path)
        first = metadata[0]
        family = first['task_family']
        record = {'pair_id': first['pair_id'], 'task_family': family, 'language': first['language'],
                  'source_dataset': first['source_dataset'], 'group_keys': first['group_keys'],
                  'material_sha256': first['material_sha256'],
                  'target_tokens_by_operation': [row['target_tokens_including_eos'] for row in metadata],
                  'span_tokens_by_operation': [row['strict_role_tokens'] for row in metadata]}
        for mode, x in values.items():
            if x is None:
                skipped[(mode, 'dev', family)] += 1
                continue
            global_proto, held_proto = prototypes[mode]
            global_scores = cosine_rows(x, global_proto)
            held_scores = cosine_rows(x, held_proto[families.index(family)])
            record[mode + '_global_correct'] = float(np.mean(np.argmax(global_scores, axis=1) == np.arange(4)))
            record[mode + '_held_family_correct'] = float(np.mean(np.argmax(held_scores, axis=1) == np.arange(4)))
            record[mode + '_held_family_margin'] = float(np.mean(np.diag(held_scores) - (held_scores.sum(axis=1) - np.diag(held_scores)) / 3))
            centered = x - (x.sum(axis=0, keepdims=True) - x) / 3
            selected_score, random_score = [], []
            for op in range(4):
                positions, signs, randoms, _ = masks[mode][op]
                selected_score.append(float(centered[op, positions] @ signs / np.sqrt(len(positions))))
                random_score.append(float(np.mean([centered[op, ix] @ sg / np.sqrt(len(ix)) for ix, sg in randoms])))
            record[mode + '_selected_specificity'] = float(np.mean(selected_score))
            record[mode + '_random_specificity'] = float(np.mean(random_score))
            record[mode + '_selected_minus_random'] = float(np.mean(np.asarray(selected_score) - np.asarray(random_score)))
            mat = x @ x.T
            x_layer = x.reshape(4, L, C)
            norms = np.linalg.norm(x_layer, axis=2)
            denom = norms[:, None, :] * norms[None, :, :]
            dots = np.einsum('ilk,jlk->ijl', x_layer, x_layer, optimize=True)
            layer_mat = np.divide(dots, denom, out=np.full_like(dots, np.nan), where=denom > 1e-20)
            if not np.isfinite(layer_mat).all():
                raise ValueError('unexpected zero layer gate vector')
            matrix_sums.setdefault((mode, family), np.zeros((4, 4), dtype=np.float64))[:] += mat
            layer_sums.setdefault((mode, family), np.zeros((4, 4, L), dtype=np.float64))[:] += layer_mat
            matrix_counts[(mode, family)] += 1
        records.append(record)
        if index % 100 == 0:
            print('ANALYZE_DEVELOPMENT_PROGRESS', index, '/', len(dev_paths), flush=True)
    if not records:
        raise ValueError('no development groups')
    with (partial / 'development_group_metrics.jsonl').open('x', encoding='utf8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    metrics = ('global_correct', 'held_family_correct', 'held_family_margin', 'selected_specificity',
               'random_specificity', 'selected_minus_random')
    summaries = []
    for family in ['ALL'] + families:
        subset = records if family == 'ALL' else [r for r in records if r['task_family'] == family]
        for mode in MODES:
            for metric in metrics:
                summaries.append({'family': family, 'mode': mode, 'metric': metric,
                                  **summarize_groups(subset, mode + '_' + metric)})
    matrices = []
    for key, total in sorted(matrix_sums.items()):
        mode, family = key
        n = matrix_counts[key]
        matrices.append({'mode': mode, 'family': family, 'n': n, 'whole_gate_cosine': (total / n).tolist(),
                         'per_layer_gate_cosine': (layer_sums[key] / n).tolist()})
    report = {'status': 'partial_exploratory' if args.allow_partial else 'complete_exploratory',
              'checkpoint': args.checkpoint, 'input_shards': len(paths), 'expected_shards': expected,
              'operations': list(OPS), 'families': families,
              'train_valid_groups_by_mode_family': {mode: dict(counts[mode]) for mode in MODES},
              'development_groups': len(records), 'excluded_groups': {str(k): v for k, v in skipped.items()},
              'definitions': {'prototype': 'family-balanced mean of per-sample L2-normalized gate gradients from train only',
                  'held_family_correct': 'fraction of four task views nearest to their own operation prototype, excluding their family from all prototypes',
                  'selected_minus_random': 'paired dev specificity score for top 1% train positions minus average of ten same-layer random controls',
                  'missing': 'if any of the four views has a missing or zero role gradient, exclude that material from paired span analysis'},
              'summaries': summaries, 'same_material_cosine_matrices': matrices,
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'source_provenance_sha256': sha(root / 'provenance.json'),
              'limitations': cfg['limitations'] + ['Partial snapshots are not final estimates.',
                  'Bootstrap is over known source/material clusters of fixed model states, not training seeds.',
                  'Classification and top-position specificity can reflect task format, token words, family or language.',
                  'Train-selected and development-evaluated channel gates are diagnostic; no model is trained or intervened on.'],
              'updated_utc': datetime.now(timezone.utc).isoformat()}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('NEURON_ANALYSIS_COMPLETE', str(dest), 'groups', len(records), flush=True)


if __name__ == '__main__':
    main()
