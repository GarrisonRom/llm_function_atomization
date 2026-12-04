#!/usr/bin/env python3
"""Report original and conservatively relaxed label parsing side by side.

Only an initial '@A' or '@B' is added to the existing Choose parser.  The
original recorded parser output is retained as the strict-format result.
Neither match to source labels nor parseability verifies reasons or evidence.
"""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'outputs/experiments/research_reset_v0_1/supervised_guided_cross_source_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')
ARMS = ('ordinary_sft', 'supervised_direction', 'other_function_direction', 'matched_random_direction')


def relaxed_label(row):
    parsed = row['parsed_label']
    if parsed is not None or row['operation'] != 'choose':
        return parsed
    match = re.match(r'^@([AB])(?:[\s:.)\-]|$)', row['generated'].strip(), flags=re.I)
    return match.group(1).upper() if match else None


def outcomes(rows, parser):
    matrix = Counter()
    for row in rows:
        if row['generated'] is None:
            continue
        matrix[(row['reference'], parser(row))] += 1
    entries = [{'source_reference': reference, 'parsed': parsed, 'count': count}
               for (reference, parsed), count in sorted(matrix.items(), key=lambda x: (x[0][0], str(x[0][1])))]
    return {'generated': sum(matrix.values()),
            'matches_source_label': sum(v for (ref, parsed), v in matrix.items() if ref == parsed),
            'unparsed': sum(v for (_, parsed), v in matrix.items() if parsed is None),
            'confusion': entries}


def main():
    data = {}
    for operation in OPS:
        data[operation] = {}
        for arm in ARMS:
            path = EXP / 'arms' / operation / arm
            result = json.loads((path / 'result.json').read_text(encoding='utf8'))
            rows = [json.loads(line) for line in (path / 'per_sample.jsonl').read_text(encoding='utf8').splitlines()]
            if result['status'] != 'complete' or len(rows) != result['n']:
                raise ValueError('incomplete or inconsistent cross-source result')
            item = {'n': result['n'], 'mean_reference_nll': result['mean_reference_nll']}
            if operation in ('judge', 'choose'):
                item['strict_original'] = outcomes(rows, lambda row: row['parsed_label'])
                item['relaxed_initial_at_sign'] = outcomes(rows, relaxed_label)
                item['recovered_ids'] = [row['sample_id'] for row in rows if row['generated'] is not None
                                         and row['parsed_label'] is None and relaxed_label(row) is not None]
            data[operation][arm] = item
    print(json.dumps({'interpretation': 'source label agreement, not verified task correctness or evidence quality',
                      'relaxed_rule': 'only additional accepted Choose prefix is @A or @B',
                      'results': data}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
