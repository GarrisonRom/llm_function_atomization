#!/usr/bin/env python3
"""Summarize paired one-step projection diagnostics on candidate probes."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_projection_v0_1'
SOURCE = BASE / 'summary.json'
DEST = BASE / 'paired_summary_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
BRANCHES = ('matched_projection', 'wrong_reference_projection', 'random_tangent')
EPS = 1e-6


def describe(values):
    return {'n': len(values), 'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values), 'below_minus_1e-6': sum(x < -EPS for x in values),
            'within_1e-6': sum(abs(x) <= EPS for x in values), 'above_1e-6': sum(x > EPS for x in values)}


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    data = json.loads(SOURCE.read_text(encoding='utf8'))
    if data['status'] != 'complete' or len(data['states']) != 3:
        raise ValueError('projection experiment incomplete')
    batches = [(state, key, batch) for state, details in data['states'].items()
               for key, batch in details['batches'].items()]
    if len(batches) != 12:
        raise ValueError('unexpected number of paired local updates')
    comparisons = {}
    for left, right in [('matched_projection', 'ordinary_sft'),
                        ('matched_projection', 'wrong_reference_projection'),
                        ('matched_projection', 'random_tangent')]:
        by_operation = {}
        for op in OPS:
            diffs = [batch['branches'][left]['probe']['groups'][op]['mean_sample_nll']
                     - batch['branches'][right]['probe']['groups'][op]['mean_sample_nll']
                     for _, _, batch in batches]
            by_operation[op] = describe(diffs)
        comparisons[left + '_minus_' + right] = by_operation
    geometry = {}
    for branch in BRANCHES:
        geometry[branch] = {}
        for metric in ('preclip_grad_l2', 'gradient_cosine_to_ordinary', 'actual_update_l2',
                       'actual_update_cosine_to_ordinary', 'negative_actual_update_cosine_to_assigned_gradient'):
            vals = [batch['branches'][branch][metric] for _, _, batch in batches]
            if any(v is None for v in vals):
                raise ValueError('zero vector: ' + branch + '/' + metric)
            geometry[branch][metric] = describe(vals)
        ratios = [batch['branches'][branch]['actual_update_l2'] / batch['branches']['ordinary_sft']['actual_update_l2']
                  for _, _, batch in batches]
        geometry[branch]['actual_update_l2_ratio_to_ordinary'] = describe(ratios)
    matrix = []
    for state, key, batch in batches:
        row = {'checkpoint': state, 'batch': key, 'operations': {}}
        for op in OPS:
            row['operations'][op] = {branch: batch['branches'][branch]['probe']['groups'][op]['mean_sample_nll']
                                      for branch in ('ordinary_sft',) + BRANCHES}
        matrix.append(row)
    out = {'status': 'complete', 'source': str(SOURCE.relative_to(ROOT)),
           'training_seed': data['training_seed'], 'sampling_seed': data['sampling_seed'],
           'local_updates': len(batches), 'nll_difference_tie_tolerance': EPS,
           'comparisons': comparisons, 'geometry': geometry, 'batch_matrix': matrix,
           'limitations': ['The 12 local updates share three checkpoints and the same 64 probes; they are not independent full runs.',
               'Negative NLL differences mean greater probability assigned to a fixed reference; they do not measure answer correctness.',
               'The 1e-6 tolerance is only a display convention, not a statistical significance threshold.',
               'See source summary for candidate labels, model and design limitations.']}
    with DEST.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print('PROJECTION_PAIRED_SUMMARY_COMPLETE', DEST, flush=True)
    print(json.dumps({'comparisons': comparisons, 'geometry': geometry}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
