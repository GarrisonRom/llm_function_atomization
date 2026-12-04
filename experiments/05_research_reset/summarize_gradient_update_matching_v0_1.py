#!/usr/bin/env python3
"""Report local NLL and update matching residuals without filtering failures."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/experiments/research_reset_v0_1/gradient_update_matching_v0_1'
SOURCE, DEST = BASE/'summary.json', BASE/'paired_summary_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def stats(values):
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None,
            'negative': sum(x < 0 for x in values), 'zero': sum(x == 0 for x in values),
            'positive': sum(x > 0 for x in values)}


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    data = json.loads(SOURCE.read_text(encoding='utf8'))
    if data['status'] != 'complete' or len(data['states']) != 3:
        raise ValueError('incomplete source')
    records = [(state, key, batch) for state, v in data['states'].items() for key, batch in v['batches'].items()]
    if len(records) != 12:
        raise ValueError('unexpected number of local comparisons')
    comparisons = {}
    for control in ('ordinary_sft', 'wrong_reference', 'random_tensorwise'):
        all_groups = {}
        for op in OPS:
            by_state = {}
            aggregate = []
            for state in sorted(data['states']):
                values = []
                for s, _, batch in records:
                    if s != state:
                        continue
                    comp = batch['ordinary_sft'] if control == 'ordinary_sft' else batch['controls'][control]
                    difference = (batch['matched_projection']['probe']['groups'][op]['mean_sample_nll']
                                  - comp['probe']['groups'][op]['mean_sample_nll'])
                    values.append(difference)
                by_state[state] = stats(values)
                aggregate.extend(values)
            all_groups[op] = {'all': stats(aggregate), 'by_checkpoint': by_state}
        comparisons['projection_minus_' + control] = all_groups
    matching = {}
    for control in ('wrong_reference', 'random_tensorwise'):
        items = [batch['controls'][control] for _, _, batch in records]
        matching[control] = {'passed': sum(item['match_pass'] for item in items), 'total': len(items),
            'angle_absolute_error_radians': stats([item['angle_absolute_error_radians'] for item in items]),
            'angle_relative_to_tolerance': stats([item['angle_absolute_error_radians']/item['angle_tolerance_radians'] for item in items]),
            'norm_relative_error': stats([item['norm_relative_error'] for item in items]),
            'lr_multiplier': stats([item['lr_multiplier'] for item in items]),
            'alpha': stats([item['alpha'] for item in items])}
    out = {'status': 'complete', 'local_batches': len(records), 'training_seed': data['training_seed'],
        'source': str(SOURCE.relative_to(ROOT)), 'matching': matching, 'comparisons': comparisons,
        'limitations': ['NLL is fixed-reference predictability, not generated-answer quality.',
            'Local batches share one candidate-development probe set and three checkpoints, not independent full trainings.',
            'Control gradient and LR are calibrated differently; update norm/angle matching leaves coordinate differences.',
            'Only matching-pass pairs may be described as matched.', 'No statistical significance is claimed.']}
    with DEST.open('x', encoding='utf8', newline='\n') as h:
        json.dump(out, h, ensure_ascii=False, indent=2)
        h.write('\n')
    print('UPDATE_MATCH_SUMMARY_COMPLETE', DEST, flush=True)
    print(json.dumps({'matching': matching, 'comparisons': comparisons}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
