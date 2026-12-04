#!/usr/bin/env python3
"""Classify held-out materials using matched channel-gate gradients.

Four class prototypes are computed from separate training materials. For the
primary comparison, each development task is scored against prototypes fitted
without any training material from that task's family. No model is updated.
"""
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
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('whole', 'span')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].tobytes().decode('utf8'))
        if len(metadata) != 4 or tuple(x['operation'] for x in metadata) != OPS:
            raise ValueError('invalid matched tasks: ' + str(path))
        if any(x['pair_id'] != metadata[0]['pair_id'] or x['split'] != metadata[0]['split']
               or x['task_family'] != metadata[0]['task_family'] for x in metadata):
            raise ValueError('metadata mismatch: ' + str(path))
        vectors = {}
        for mode in MODES:
            x = archive[mode + '_gate'].reshape(4, -1).astype(np.float32, copy=False)
            norms = np.linalg.norm(x, axis=1)
            good = np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > 1e-20)
            vectors[mode] = None if not good.all() else x / norms[:, None]
    return metadata, vectors


def matrix_stats(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    row_totals = matrix.sum(axis=1)
    return {'matrix': matrix.tolist(), 'rows_actual_columns_predicted': list(OPS),
            'n_tasks': int(matrix.sum()), 'n_material_groups': int(matrix.sum() // 4),
            'accuracy': float(matrix.trace() / matrix.sum()) if matrix.sum() else None,
            'per_function_recall': {op: (float(matrix[i, i] / row_totals[i]) if row_totals[i] else None)
                                    for i, op in enumerate(OPS)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    checkpoint = args.checkpoint
    if checkpoint not in [x['name'] for x in cfg['checkpoints']]:
        raise ValueError('unknown checkpoint')
    base = ROOT / cfg['output_directory']
    paths = sorted((base / 'shards' / checkpoint).glob('*.npz'))
    expected = len(cfg['families']) * (cfg['train_groups_per_family'] + cfg['development_groups_per_family'])
    if len(paths) != expected:
        raise ValueError(f'incomplete checkpoint: {len(paths)}/{expected}')
    dest = base / 'classification_v0_1' / checkpoint
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    families = cfg['families']
    dimension = 28 * 6144
    sums = {mode: np.zeros((len(families), 4, dimension), dtype=np.float64) for mode in MODES}
    counts = {mode: Counter() for mode in MODES}
    exclusions = Counter()
    dev = []
    for no, path in enumerate(paths, 1):
        metadata, vectors = read(path)
        first = metadata[0]
        if first['task_family'] not in families:
            raise ValueError('unexpected family')
        if first['split'] == 'candidate_validation':
            dev.append(path)
            continue
        if first['split'] != 'candidate_train':
            raise ValueError('unexpected split')
        f = families.index(first['task_family'])
        for mode, x in vectors.items():
            if x is None:
                exclusions[('train', mode, first['task_family'])] += 1
                continue
            sums[mode][f] += x
            counts[mode][first['task_family']] += 1
        if no % 500 == 0:
            print('CLASSIFY_TRAIN_READ', no, '/', len(paths), flush=True)
    if len(dev) != 500:
        raise ValueError('unexpected number of development groups')
    prototypes = {}
    for mode in MODES:
        if any(counts[mode][family] == 0 for family in families):
            raise ValueError('missing valid training stratum for ' + mode)
        per_family = np.stack([sums[mode][i] / counts[mode][family] for i, family in enumerate(families)])
        global_proto = per_family.mean(axis=0).astype(np.float32)
        held = np.stack([np.delete(per_family, i, axis=0).mean(axis=0)
                         for i in range(len(families))]).astype(np.float32)
        def unit(x):
            norms = np.linalg.norm(x, axis=-1, keepdims=True)
            if np.any(norms <= 1e-20) or not np.isfinite(norms).all():
                raise ValueError('zero prototype')
            return x / norms
        prototypes[mode] = {'all_train_families': unit(global_proto),
                            'held_out_family': unit(held)}
    matrices = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    n_groups = Counter()
    predictions = partial / 'development_predictions.jsonl'
    with predictions.open('x', encoding='utf8') as out:
        for no, path in enumerate(dev, 1):
            metadata, vectors = read(path)
            first = metadata[0]
            family = first['task_family']
            fi = families.index(family)
            result = {'pair_id': first['pair_id'], 'task_family': family,
                      'language': first['language'], 'source_dataset': first['source_dataset'],
                      'views': []}
            for op_index, row in enumerate(metadata):
                result['views'].append({'actual': row['operation'], 'sample_id': row['sample_id'],
                                        'strict_role_tokens': row['strict_role_tokens']})
            for mode, x in vectors.items():
                if x is None:
                    exclusions[('development', mode, family)] += 1
                    continue
                for reference in ('held_out_family', 'all_train_families'):
                    proto = prototypes[mode][reference]
                    if reference == 'held_out_family':
                        proto = proto[fi]
                    cosine = x @ proto.T
                    predicted = np.argmax(cosine, axis=1)
                    for op_index, prediction in enumerate(predicted):
                        for stratum in ('ALL', family):
                            matrices[(mode, reference, stratum)][op_index, prediction] += 1
                        result['views'][op_index][mode + '_' + reference] = {
                            'predicted': OPS[int(prediction)],
                            'cosines': [float(value) for value in cosine[op_index]]}
                    n_groups[(mode, reference, family)] += 1
            out.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            if no % 100 == 0:
                print('CLASSIFY_DEVELOPMENT', no, '/', len(dev), flush=True)
    results = []
    for mode in MODES:
        for reference in ('held_out_family', 'all_train_families'):
            for family in ['ALL'] + families:
                results.append({'gradient': mode, 'reference': reference, 'family': family,
                                **matrix_stats(matrices[(mode, reference, family)])})
    report = {'status': 'complete_exploratory', 'checkpoint': checkpoint,
              'operations': list(OPS), 'training_groups_by_gradient_and_family': {m: dict(counts[m]) for m in MODES},
              'development_groups_total': len(dev),
              'excluded_groups': [{'split': k[0], 'gradient': k[1], 'family': k[2], 'count': v}
                                  for k, v in sorted(exclusions.items())],
              'method': {'representation': '28 x 6144 signed exact channel-gate derivatives, flattened and L2 normalized',
                         'prototype': 'family-balanced means of normalized training gradients for each operation',
                         'held_out_family': 'each development task uses reference directions fitted from the other four training task families',
                         'all_train_families': 'uses all five training families, including the same family as development',
                         'decision': 'choose the function with greatest cosine similarity independently for each task',
                         'missing': 'exclude an entire matched material group if any of its four views is unavailable or zero'},
              'results': results, 'predictions_sha256': sha(predictions), 'config_sha256': sha(CONFIG),
              'script_sha256': sha(Path(__file__)), 'observation_provenance_sha256': sha(base / 'provenance.json'),
              'limitations': ['Teacher-forced local channel-gate gradients; no fine-tuning or task accuracy is evaluated.',
                 'Function is confounded with instructions, output format, labels, output tokens, lengths and content.',
                 'Held-out task family still shares task construction and output templates across families.',
                 'One fixed model state per checkpoint; train/dev references and span labels remain incompletely reviewed.',
                 'Complete-case matched-group filtering means span and whole use different material populations.',
                 'Development data and task families have been used exploratorily; no final held-out test was read.'],
              'updated_utc': datetime.now(timezone.utc).isoformat()}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    for row in results:
        if row['family'] == 'ALL':
            print('CLASSIFICATION', json.dumps(row, ensure_ascii=False), flush=True)
    print('CLASSIFICATION_COMPLETE', str(dest), flush=True)


if __name__ == '__main__':
    main()
