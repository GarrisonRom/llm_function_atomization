#!/usr/bin/env python3
"""Measure operation contrasts at exactly shared input spans and model sites."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

import numpy as np

from observe import ROOT, sha, write_json

CONFIG = ROOT / 'configs/training/matched_span_structure_probe_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def unit(x):
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    return v / norm if math.isfinite(norm) and norm > 1e-12 else None


def distribution(values):
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {'count': len(a), 'median': float(np.median(a)), 'mean': float(a.mean()),
            'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['output_directory']
    source = run / 'main'
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf8'))
    if manifest['status'] != 'complete_observation' or manifest['config_sha256'] != sha(CONFIG):
        raise ValueError('source observations not complete or config changed')
    out = run / 'span_analysis_v0_1'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    by_group, detail = [], []
    span_counts, pair_cosines = Counter(), defaultdict(list)
    for meta_file in sorted(source.glob('group_*.json')):
        item = json.loads(meta_file.read_text(encoding='utf8'))
        view = {r['operation']: r for r in item['views']}
        if set(view) != set(OPS):
            raise ValueError('missing operation view')
        indices = {op: {s['shared_span_id']: i for i, s in enumerate(view[op]['spans'])
                        if 'shared_span_id' in s} for op in OPS}
        common = set(indices[OPS[0]])
        if any(set(indices[op]) != common for op in OPS):
            raise ValueError('incomplete matched span')
        span_counts[(item['split'], item['family'], 'groups')] += 1
        span_counts[(item['split'], item['family'], 'groups_with_shared')] += int(bool(common))
        span_counts[(item['split'], item['family'], 'shared_spans')] += len(common)
        accumulated = {'mlp': [], 'heads': []}
        with np.load(meta_file.with_suffix('.npz'), allow_pickle=False) as a:
            for sid in sorted(common):
                pieces = []
                for op in OPS:
                    span = view[op]['spans'][indices[op][sid]]
                    pieces.append(view[op]['input_ids'][span['start']:span['end']])
                if any(p != pieces[0] for p in pieces[1:]):
                    raise ValueError('shared span token mismatch')
                row = {'split': item['split'], 'family': item['family'], 'pair_id': item['pair_id'],
                       'shared_span_id': sid, 'token_count': len(pieces[0]), 'cosines': {}}
                for kind, suffix in (('mlp', '_mlp'), ('heads', '_heads')):
                    vecs = [unit(a[op + suffix][indices[op][sid]]) for op in OPS]
                    if any(x is None for x in vecs):
                        continue
                    matrix = np.stack(vecs)
                    delta = matrix - (matrix.sum(axis=0, keepdims=True) - matrix) / 3.0
                    accumulated[kind].append(delta)
                    for x in range(4):
                        for y in range(x + 1, 4):
                            key = f'{OPS[x]}__{OPS[y]}'
                            value = float(matrix[x] @ matrix[y])
                            row['cosines'].setdefault(kind, {})[key] = value
                            pair_cosines[(kind, item['split'], item['family'], key)].append(value)
                detail.append(row)
        if accumulated['mlp']:
            by_group.append({'split': item['split'], 'family': item['family'], 'pair_id': item['pair_id'],
                'mlp': np.mean(np.stack(accumulated['mlp']), axis=0, dtype=np.float64).astype(np.float32),
                'heads': np.mean(np.stack(accumulated['heads']), axis=0, dtype=np.float64).astype(np.float32)
                         if accumulated['heads'] else None})
    selected, generalization = {}, []
    for kind, width, keep in (('mlp', manifest['mlp_channels_per_layer'], 256),
                              ('heads', manifest['attention_heads_per_layer'], 32)):
        for family_index, heldout in enumerate(cfg['families']):
            train = [g for g in by_group if g['split'] == 'candidate_train' and g['family'] != heldout and g[kind] is not None]
            dev = [g for g in by_group if g['split'] == 'candidate_validation' and g['family'] == heldout and g[kind] is not None]
            if not train or not dev:
                continue
            average = np.mean(np.stack([g[kind] for g in train]), axis=0, dtype=np.float64).astype(np.float32)
            for op_index, op in enumerate(OPS):
                mean = average[op_index]
                ranked = np.argsort(-np.abs(mean), kind='stable')[:keep]
                selected[f'{kind}__{heldout}__{op}'] = ranked
                rng = np.random.default_rng(cfg['seed'] + family_index * 100 + op_index + (1000 if kind == 'heads' else 0))
                masks = {'selected': ranked}
                for rep in range(3):
                    masks[f'random_{rep}'] = np.concatenate([
                        layer * width + rng.choice(width, size=int(np.sum(ranked // width == layer)), replace=False)
                        for layer in range(manifest['layers'])])
                means = {}
                for name, idx in masks.items():
                    v = unit(mean[idx])
                    if v is None:
                        continue
                    values = [float(g[kind][op_index, idx] @ v) for g in dev]
                    means[name] = distribution(values)
                generalization.append({'kind': kind, 'heldout_family': heldout, 'operation': op,
                    'training_groups': len(train), 'validation_groups': len(dev), 'positions': keep,
                    'train_selected_vs_random_heldout_projection': means})
    np.savez(out / 'selected_positions.npz', **selected)
    with (out / 'per_span.jsonl').open('x', encoding='utf8') as stream:
        for row in detail:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'complete_exploratory', 'groups': manifest['groups'],
        'groups_with_shared_spans': len(by_group),
        'coverage': {'/'.join(key): value for key, value in span_counts.items()},
        'aligned_span_same_input_cosines': {'/'.join(key): distribution(values) for key, values in pair_cosines.items()},
        'location_generalization': generalization, 'per_span_sha256': sha(out / 'per_span.jsonl'),
        'selected_positions_sha256': sha(out / 'selected_positions.npz'),
        'limitations': ['Input spans are matched by token identity, not automatically proven to express the same semantic operation.',
            'Positional gate gradients reflect full reference NLL and may be driven by prompt/target format, context and token values.',
            'Location selection uses known operation labels only after span collection; it is a supervised diagnostic, not an unsupervised discovery claim.',
            'Matched source groups rather than individual spans are the independent unit for coordinate selection and held-out projections.',
            'Four familiar data families and ten candidate-validation groups per held-out family are exploratory.',
            'No causal intervention, direct weight update, or task-quality outcome is measured here.']}
    write_json(out / 'summary.json', report)
    print('MATCHED_SPAN_STRUCTURE_ANALYSIS_COMPLETE', json.dumps({
        'groups_with_shared_spans': len(by_group), 'spans': len(detail), 'coverage': report['coverage'],
        'generalization_conditions': len(generalization)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
