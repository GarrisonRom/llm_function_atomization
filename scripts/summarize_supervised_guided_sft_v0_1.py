#!/usr/bin/env python3
"""Summarize paired dev NLL differences for the completed exploratory SFT arms.

The interval resamples evaluation answers, not training seeds or datasets.
It is descriptive and does not validate the references or generated outputs.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'outputs/experiments/research_reset_v0_1/supervised_guided_sft_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')
ARMS = ('ordinary_sft', 'supervised_direction', 'other_function_direction', 'matched_random_direction')
SEED = 20261120
RESAMPLES = 10000


def paired_values(result, operation):
    rows = result['evaluation'][operation]['per_answer']
    values = {row['sample_id']: float(row['nll']) for row in rows}
    if len(values) != len(rows) or not all(math.isfinite(v) for v in values.values()):
        raise ValueError('nonunique sample IDs or nonfinite reference NLL')
    return values


def bootstrap_mean_interval(values, rng):
    if not values:
        raise ValueError('empty paired differences')
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES))
    return [means[int(RESAMPLES * 0.025)], means[int(RESAMPLES * 0.975) - 1]]


def main():
    rng = random.Random(SEED)
    comparisons = {}
    for operation in OPS:
        results = {arm: json.loads((EXP / 'arms' / operation / arm / 'result.json').read_text(encoding='utf8'))
                   for arm in ARMS}
        if any(result['status'] != 'complete' for result in results.values()):
            raise ValueError('all SFT arms must be complete')
        baseline = paired_values(results['ordinary_sft'], operation)
        ids = sorted(baseline)
        comparisons[operation] = {}
        for arm in ARMS:
            values = paired_values(results[arm], operation)
            if set(values) != set(baseline):
                raise ValueError('development samples differ across training branches')
            differences = [values[sid] - baseline[sid] for sid in ids]
            comparisons[operation][arm] = {
                'n': len(ids),
                'mean_reference_nll': sum(values.values()) / len(values),
                'mean_nll_difference_from_ordinary': sum(differences) / len(differences),
                'paired_answer_bootstrap_95_percent_interval': bootstrap_mean_interval(differences, rng),
                'answers_lower': sum(d < -1e-8 for d in differences),
                'answers_higher': sum(d > 1e-8 for d in differences),
                'answers_equal': sum(abs(d) <= 1e-8 for d in differences),
            }
    print(json.dumps({
        'seed': SEED,
        'resamples': RESAMPLES,
        'interpretation': 'lower reference NLL is not independently verified correctness',
        'limitations': ['single training seed and random direction', 'weak answer-level span labels',
                        'source, task and format confounded',
                        'interval resamples answers only, not runs, models or datasets'],
        'comparison': comparisons,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
