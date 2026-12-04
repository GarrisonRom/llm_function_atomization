#!/usr/bin/env python3
"""Describe recorded functional-gradient weighting dynamics on training data."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
DEST = BASE / 'audits/training_dynamics_v0_1.json'
CONDITIONS = ('alignment', 'shuffle')
SEED = 20261117


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def describe(values):
    if not values:
        return {'count': 0, 'mean': None, 'median': None, 'min': None, 'max': None}
    return {'count': len(values), 'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values)}


def correlation(x, y):
    if len(x) < 2 or len(x) != len(y):
        return None
    xm, ym = statistics.mean(x), statistics.mean(y)
    sx = sum((v - xm) ** 2 for v in x)
    sy = sum((v - ym) ** 2 for v in y)
    if sx == 0 or sy == 0:
        return None
    return sum((a-xm)*(b-ym) for a,b in zip(x,y,strict=True))/math.sqrt(sx*sy)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads((BASE / 'data/manifest.json').read_text(encoding='utf8'))
    source = BASE / 'data/train.jsonl'
    if sha(source) != manifest['train_sha256']:
        raise ValueError('source data mismatch')
    rows = read(source)
    by_id = {r['sample_id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('duplicate training ID')
    report = {'status': 'complete', 'source_sha256': sha(source), 'script_sha256': sha(Path(__file__)),
        'conditions': {}, 'limitations': [
            'These are training-log descriptions, not development-set task performance.',
            'Only operation groups with at least two samples have per-sample weighting records.',
            'The reference examples, batch composition and model state change across steps and epochs.',
            'Within-example correlations across epochs do not isolate any one of these changes.',
            'Some repeated visits share the same example and are not independent observations.',
            'Cosine similarities and weight changes do not demonstrate a functional mechanism or causality.',
            'Heuristic roles are unreviewed; invalid/missing spans receive neutral final weight.']}
    for condition in CONDITIONS:
        folder = BASE / 'adapters' / f'{condition}_seed{SEED}'
        if not (folder / 'result.json').exists():
            continue
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        if result['status'] != 'complete' or result['data_sha256'] != sha(source):
            raise ValueError('incomplete training or wrong data')
        groups = collections.defaultdict(lambda: {'cosines': [], 'weights': [], 'abs_changes': [], 'missing': 0,
            'sample_ids': set(), 'assigned_differs': 0, 'epoch_cosines': collections.defaultdict(list)})
        sample_epoch = {}
        for rec in read(folder / 'train_log.jsonl'):
            per_op = collections.defaultdict(list)
            for detail in rec['weights']:
                row = by_id[detail['sample_id']]
                if row['operation'] != detail['operation']:
                    raise ValueError('operation mismatch')
                per_op[row['operation']].append(detail)
                key = (row['sample_id'], rec['epoch'])
                if key in sample_epoch:
                    raise ValueError('duplicate same-epoch sample')
                sample_epoch[key] = (row, detail)
                for group in (row['operation'], row['operation'] + '/' + row['task_kind'],
                              row['operation'] + '/language:' + row['language'],
                              row['operation'] + '/source:' + row['source']['dataset_id']):
                    g = groups[group]
                    g['sample_ids'].add(row['sample_id'])
                    g['weights'].append(detail['normalized_weight'])
                    g['abs_changes'].append(abs(detail['normalized_weight'] - 1.0))
                    g['assigned_differs'] += int(abs(detail['assigned_raw_weight']-detail['raw_alignment_weight']) > 1e-12)
                    if detail['cosine'] is None:
                        g['missing'] += 1
                        if detail['normalized_weight'] != 1.0:
                            raise ValueError('missing focus is not neutral')
                    else:
                        g['cosines'].append(detail['cosine'])
                        g['epoch_cosines'][str(rec['epoch'])].append(detail['cosine'])
            for items in per_op.values():
                if not math.isclose(sum(x['normalized_weight'] for x in items), len(items), abs_tol=1e-7):
                    raise ValueError('total operation weight differs')
        group_summary = {}
        for key, g in sorted(groups.items()):
            group_summary[key] = {'unique_samples': len(g['sample_ids']), 'recorded_visits': len(g['weights']),
                'missing_gradient_visits': g['missing'], 'assigned_different_raw_weight_visits': g['assigned_differs'],
                'cosines': describe(g['cosines']), 'normalized_weights': describe(g['weights']),
                'absolute_weight_changes': describe(g['abs_changes']),
                'cosines_by_epoch': {epoch: describe(vals) for epoch, vals in sorted(g['epoch_cosines'].items())}}
        paired = collections.defaultdict(lambda: {'cos1': [], 'cos2': [], 'weight1': [], 'weight2': [],
                                                   'cos_sign_change': 0, 'weight_side_change': 0})
        for (sample_id, epoch), (row, first) in sample_epoch.items():
            if epoch != 1 or (sample_id, 2) not in sample_epoch:
                continue
            second = sample_epoch[(sample_id, 2)][1]
            if first['cosine'] is None or second['cosine'] is None:
                continue
            g = paired[row['operation']]
            g['cos1'].append(first['cosine'])
            g['cos2'].append(second['cosine'])
            g['weight1'].append(first['normalized_weight'])
            g['weight2'].append(second['normalized_weight'])
            g['cos_sign_change'] += int(first['cosine'] * second['cosine'] < 0)
            g['weight_side_change'] += int((first['normalized_weight']-1)*(second['normalized_weight']-1) < 0)
        paired_summary = {key: {'samples_with_two_valid_logged_visits': len(g['cos1']),
            'cosine_pearson_correlation': correlation(g['cos1'],g['cos2']),
            'weight_pearson_correlation': correlation(g['weight1'],g['weight2']),
            'cosine_sign_changes': g['cos_sign_change'], 'weight_side_changes': g['weight_side_change']}
            for key,g in sorted(paired.items())}
        report['conditions'][condition] = {'training_result_sha256': sha(folder / 'result.json'),
            'training_log_sha256': sha(folder / 'train_log.jsonl'), 'groups': group_summary,
            'same_sample_between_epochs': paired_summary}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('x', encoding='utf8', newline='\n') as h:
        json.dump(report, h, ensure_ascii=False, indent=2)
        h.write('\n')
    print('FUNCTION_WEIGHT_DYNAMICS_COMPLETE', str(DEST), sha(DEST), flush=True)
    for condition, result in report['conditions'].items():
        print('DYNAMICS_PAIRED', condition, json.dumps(result['same_sample_between_epochs'],ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
