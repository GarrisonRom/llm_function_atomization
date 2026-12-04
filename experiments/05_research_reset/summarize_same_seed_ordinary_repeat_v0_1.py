#!/usr/bin/env python3
"""Compare two already-trained same-seed ordinary-SFT adapters on candidate dev.

The earlier adapter exists because v0.1 was interrupted after ordinary SFT.
This does not start a new training run or constitute multiple-seed validation.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'outputs/experiments/research_reset_v0_1'
NAME = 'ordinary_seed20261117'
OLD = PARENT / 'function_gradient_weighting_v0_1'
NEW = PARENT / 'function_gradient_weighting_v0_2'
DEST = NEW / 'audits/same_seed_ordinary_repeat_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def read_predictions(path):
    items = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
    result = {row['sample_id']: row for row in items}
    if len(result) != len(items):
        raise ValueError('duplicate prediction ID')
    return result


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    old_result = read_json(OLD / 'adapters' / NAME / 'result.json')
    new_result = read_json(NEW / 'adapters' / NAME / 'result.json')
    for field in ('seed', 'initial_trainable_parameters_sha256', 'training_order_sha256', 'data_sha256',
                  'source_data_sha256', 'optimizer_steps', 'examples_seen'):
        if old_result[field] != new_result[field]:
            raise ValueError('baseline repeat differs in ' + field)
    pairs = {}
    for op in ('produce', 'judge', 'choose', 'change'):
        left = read_predictions(OLD / 'evaluation' / op / NAME / 'predictions.jsonl')
        right = read_predictions(NEW / 'evaluation' / op / NAME / 'predictions.jsonl')
        if set(left) != set(right):
            raise ValueError('prediction IDs differ')
        by_task = collections.defaultdict(collections.Counter)
        for key, old in left.items():
            new = right[key]
            if (old['task_kind'], old['language']) != (new['task_kind'], new['language']):
                raise ValueError('prediction metadata differs')
            a, b = old['score']['proxy_success'], new['score']['proxy_success']
            if not isinstance(a, bool) or not isinstance(b, bool):
                raise ValueError('proxy must be boolean')
            label = 'both' if a and b else 'old_only' if a else 'new_only' if b else 'neither'
            for group in ('all', 'task:' + old['task_kind']):
                by_task[group][label] += 1
                by_task[group]['exact_output_equal'] += int(old['final_output'] == new['final_output'])
        pairs[op] = {}
        for group, values in sorted(by_task.items()):
            result = {k: values[k] for k in ('both', 'old_only', 'new_only', 'neither', 'exact_output_equal')}
            result['net_old_minus_new'] = result['old_only'] - result['new_only']
            pairs[op][group] = result
    report = {'status': 'complete', 'seed': old_result['seed'], 'old_training_result_sha256': sha(OLD/'adapters'/NAME/'result.json'),
        'new_training_result_sha256': sha(NEW/'adapters'/NAME/'result.json'), 'conditions': pairs,
        'limitations': ['Two already-existing ordinary SFT runs used the same seed; this is not a multiple-seed study.',
            'Training scripts are v0.1 and v0.2; their ordinary branches use the same settings, but the full script hashes differ.',
            'Observed outcome differences are descriptive and do not isolate a specific cause of nondeterminism.',
            'Candidate-dev automatic proxy scores are not independent human evaluation.']}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('x', encoding='utf8', newline='\n') as h:
        json.dump(report, h, ensure_ascii=False, indent=2)
        h.write('\n')
    print('SAME_SEED_ORDINARY_REPEAT_AUDIT_COMPLETE', str(DEST), sha(DEST), flush=True)
    print(json.dumps(pairs, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
