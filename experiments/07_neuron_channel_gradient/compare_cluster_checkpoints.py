#!/usr/bin/env python3
"""Compare clustering of matched development samples at two checkpoints."""
from collections import Counter
from math import log
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'outputs/experiments/research_reset_v0_1/neuron_channel_gradient_v0_1/unsupervised_clusters_v0_1'


def read_assignments(state, k):
    rows = {}
    with (RESULTS / state / f'assignments_k{k}.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] == 'candidate_validation':
                if row['sample_id'] in rows:
                    raise ValueError('duplicate sample id')
                rows[row['sample_id']] = row['cluster']
    return rows


def choose_two(value):
    return value * (value - 1) / 2


def main():
    for k in (4, 8):
        initial = read_assignments('base_initial_lora', k)
        trained = read_assignments('shared_sft_step_0512', k)
        if set(initial) != set(trained):
            raise ValueError('different development sample ids')
        counts = Counter((initial[sample], trained[sample]) for sample in initial)
        n = len(initial)
        left = Counter(initial.values())
        right = Counter(trained.values())
        mutual = sum((v / n) * log(v * n / (left[i] * right[j])) for (i, j), v in counts.items())
        left_entropy = -sum((v / n) * log(v / n) for v in left.values())
        right_entropy = -sum((v / n) * log(v / n) for v in right.values())
        same_both = sum(choose_two(v) for v in counts.values())
        same_left = sum(choose_two(v) for v in left.values())
        same_right = sum(choose_two(v) for v in right.values())
        expected = same_left * same_right / choose_two(n)
        print(json.dumps({
            'k': k, 'samples': n,
            'cross_state_nmi': 2 * mutual / (left_entropy + right_entropy),
            'cross_state_ari': (same_both - expected) / ((same_left + same_right) / 2 - expected),
            'contingency': [[counts[(i, j)] for j in range(k)] for i in range(k)],
        }))


if __name__ == '__main__':
    main()
