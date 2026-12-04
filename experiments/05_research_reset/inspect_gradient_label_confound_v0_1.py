#!/usr/bin/env python3
"""Describe MCQ label overlap against the rotating reference in a partial log.

This is an exploratory association, not a label-matched randomized intervention.
"""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'


def read_complete(path):
    text = path.read_text(encoding='utf8')
    lines = text.splitlines()
    if not text.endswith('\n'):
        lines = lines[:-1]
    return [json.loads(x) for x in lines if x]


def main():
    rows = read_complete(BASE / 'data/train.jsonl') + read_complete(BASE / 'data/references.jsonl')
    lookup = {row['sample_id']: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('duplicate ID')
    path = BASE / 'adapters/alignment_seed20261117/train_log.jsonl'
    logs = read_complete(path)
    groups = collections.defaultdict(lambda: {'cosines': [], 'weights': [], 'sample_ids': set(),
                                               'reference_ids': set(), 'epochs': collections.Counter(),
                                               'answer_labels': collections.Counter()})
    for rec in logs:
        for detail in rec['weights']:
            row = lookup[detail['sample_id']]
            if row['task_kind'] != 'mcq' or detail['cosine'] is None:
                continue
            references = [lookup[key] for key in detail['reference_sample_ids']]
            mcq_refs = [r for r in references if r['task_kind'] == 'mcq']
            if len(mcq_refs) != 1:
                raise ValueError('expected one MCQ reference')
            ref = mcq_refs[0]
            same = row['target'].strip() == ref['target'].strip()
            target = groups['same_label' if same else 'different_label']
            target['cosines'].append(detail['cosine'])
            target['weights'].append(detail['normalized_weight'])
            target['sample_ids'].add(row['sample_id'])
            target['reference_ids'].add(ref['sample_id'])
            target['epochs'][str(rec['epoch'])] += 1
            target['answer_labels'][row['target'].strip()] += 1
    output = {}
    for key, g in groups.items():
        output[key] = {'sample_visits': len(g['cosines']), 'unique_sample_ids': len(g['sample_ids']),
            'unique_reference_ids': len(g['reference_ids']), 'epochs': dict(g['epochs']),
            'sample_answer_labels': dict(g['answer_labels']), 'mean_cosine': statistics.mean(g['cosines']),
            'median_cosine': statistics.median(g['cosines']), 'mean_normalized_weight': statistics.mean(g['weights'])}
    print(json.dumps({'status': 'partial_descriptive', 'through_step': logs[-1]['step'] if logs else 0,
        'groups': output, 'limitations': [
            'Rotating references include a second table-choice task and change over training.',
            'Same-label and different-label visits may differ in task data, reference ID, training time, and answer frequencies.',
            'Repeated visits to one sample are not independent.',
            'This association does not prove that matching answer labels caused cosine differences or establishes task quality.',
            'No development or final-test labels are used.']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
