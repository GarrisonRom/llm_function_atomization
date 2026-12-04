#!/usr/bin/env python3
"""Compare token coverage of classifier-selected and matched random spans.

The Jaccard score is computed separately for each reference answer and then
averaged within each operation; overlapping windows are not independent.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/experiments/research_reset_v0_1'
PATHS = [BASE/'supervised_guided_sft_v0_1/selected_windows.jsonl',
         BASE/'supervised_random_span_sft_v0_1/selected_windows.jsonl']


def load(path):
    groups = defaultdict(lambda: {'operation': None, 'tokens': set(), 'spans': set(), 'lengths': []})
    for line in path.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        group = groups[row['sample_id']]
        if group['operation'] not in (None, row['operation']):
            raise ValueError('sample has inconsistent operation labels')
        start, end = row['start'], row['end']
        if not 5 <= end-start <= 15 or end-start != row['length']:
            raise ValueError('invalid span')
        group['operation'] = row['operation']
        group['tokens'].update(range(start, end))
        group['spans'].add((start, end))
        group['lengths'].append(end-start)
    return groups


def main():
    original, control = [load(path) for path in PATHS]
    if set(original) != set(control):
        raise ValueError('selected answer sets differ')
    by_operation = defaultdict(list)
    for sid in sorted(original):
        left, right = original[sid], control[sid]
        if left['operation'] != right['operation'] or sorted(left['lengths']) != sorted(right['lengths']):
            raise ValueError('operation or per-answer length multiset differs')
        intersection = len(left['tokens'] & right['tokens'])
        union = len(left['tokens'] | right['tokens'])
        by_operation[left['operation']].append({
            'sample_id': sid,
            'token_coverage_jaccard': intersection/union,
            'supervised_tokens_also_random': intersection/len(left['tokens']),
            'random_tokens_also_supervised': intersection/len(right['tokens']),
            'exact_span_matches': len(left['spans'] & right['spans']),
            'span_count': len(left['spans']),
        })
    summary = {}
    for op, rows in sorted(by_operation.items()):
        summary[op] = {'answers': len(rows),
                       'mean_token_coverage_jaccard': statistics.mean(r['token_coverage_jaccard'] for r in rows),
                       'mean_supervised_tokens_also_random': statistics.mean(r['supervised_tokens_also_random'] for r in rows),
                       'mean_random_tokens_also_supervised': statistics.mean(r['random_tokens_also_supervised'] for r in rows),
                       'exact_span_matches': sum(r['exact_span_matches'] for r in rows),
                       'span_count': sum(r['span_count'] for r in rows), 'per_answer': rows}
    print(json.dumps({'definition': 'per-answer Jaccard of sets of covered token positions, then equal-answer mean',
                      'limitations': ['coverage is not gradient magnitude or causal importance',
                                      'one matched random selection only'], 'by_operation': summary},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
