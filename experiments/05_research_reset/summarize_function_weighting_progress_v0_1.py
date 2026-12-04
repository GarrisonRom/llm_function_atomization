#!/usr/bin/env python3
"""Read partial single-seed training logs; no model or held-out data is loaded."""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'


def read_complete_lines(path):
    text = path.read_text(encoding='utf8')
    lines = text.splitlines()
    if not text.endswith('\n'):
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line]


def main():
    rows = read_complete_lines(BASE / 'data/train.jsonl')
    source = {row['sample_id']: row for row in rows}
    if len(source) != len(rows):
        raise ValueError('duplicate sample ID')
    results = {}
    for condition in ('alignment', 'shuffle'):
        path = BASE / 'adapters' / f'{condition}_seed20261117/train_log.jsonl'
        if not path.exists():
            continue
        logs = read_complete_lines(path)
        grouped = collections.defaultdict(lambda: {'cosines': [], 'weights': [], 'missing': 0,
                                                     'assigned_changed_vs_original': 0})
        checks = collections.Counter()
        for rec in logs:
            per_operation = collections.defaultdict(list)
            for item in rec['weights']:
                row = source[item['sample_id']]
                if row['operation'] != item['operation']:
                    raise ValueError('source/task mismatch')
                per_operation[row['operation']].append(item)
                for key in (row['operation'], row['operation'] + '/' + row['task_kind']):
                    target = grouped[key]
                    target['weights'].append(item['normalized_weight'])
                    if item['cosine'] is None:
                        target['missing'] += 1
                    else:
                        target['cosines'].append(item['cosine'])
                    target['assigned_changed_vs_original'] += int(abs(item['assigned_raw_weight'] - item['raw_alignment_weight']) > 1e-12)
                if item['cosine'] is None and item['normalized_weight'] != 1.0:
                    raise ValueError('missing focus received non-neutral weight')
            for items in per_operation.values():
                checks['operation_groups'] += 1
                if not math.isclose(sum(x['normalized_weight'] for x in items), len(items), abs_tol=1e-7):
                    raise ValueError('operation weights do not sum to sample count')
                valid = [x for x in items if x['valid_gradient']]
                if sorted(x['raw_alignment_weight'] for x in valid) != sorted(x['assigned_raw_weight'] for x in valid):
                    raise ValueError('assigned weight multiset differs')
        groups = {}
        for key, val in sorted(grouped.items()):
            cosines, weights = val.pop('cosines'), val.pop('weights')
            groups[key] = {**val, 'sample_visits_logged': len(weights), 'valid_cosine_visits': len(cosines),
                'mean_cosine': statistics.mean(cosines) if cosines else None,
                'median_cosine': statistics.median(cosines) if cosines else None,
                'mean_abs_weight_change': statistics.mean(abs(w - 1) for w in weights) if weights else None,
                'median_abs_weight_change': statistics.median(abs(w - 1) for w in weights) if weights else None,
                'weight_min': min(weights) if weights else None, 'weight_max': max(weights) if weights else None}
        if logs:
            results[condition] = {'last_step': logs[-1]['step'], 'examples_seen': logs[-1]['examples_seen'],
                'elapsed_seconds': logs[-1]['elapsed_seconds'], 'checks': dict(checks), 'groups': groups}
    print(json.dumps({'status': 'in_progress_descriptive', 'conditions': results,
        'limitations': ['Training data only; not a development outcome.', 'Visits are not independent examples.',
                        'Statistics omit operation groups with only one batch sample.',
                        'Candidate labels and cosine patterns do not prove functional causality.']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
