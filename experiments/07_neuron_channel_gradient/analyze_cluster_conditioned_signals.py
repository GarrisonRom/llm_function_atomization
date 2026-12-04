#!/usr/bin/env python3
"""Inspect cluster signals within observed metadata strata; no causal claims."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import os
import statistics

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    source = run / 'signal_analysis_initial/per_sample.jsonl'
    summary = json.loads((source.parent / 'summary.json').read_text(encoding='utf8'))
    if summary.get('status') != 'complete_exploratory' or sha(source) != summary['per_sample_sha256']:
        raise ValueError('missing or mismatched signal analysis')
    groups = defaultdict(lambda: defaultdict(list))
    with source.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] == 'candidate_train':
                key = tuple(row[field] for field in cfg['strata'])
                groups[key][row['cluster']].append(row)
    minimum = 10
    comparisons, cluster_counts = [], Counter()
    for key, clusters in sorted(groups.items()):
        eligible = [(c, items) for c, items in sorted(clusters.items()) if len(items) >= minimum]
        for (a, x), (b, y) in combinations(eligible, 2):
            cluster_counts[key[0]] += 1
            def describe(items):
                return {'samples': len(items),
                        'median_reference_loss': statistics.median(r['reference_loss'] for r in items),
                        'median_lora_gradient_norm': statistics.median(r['lora_gradient_norm'] for r in items),
                        'median_q_squared_norm_share': statistics.median(r['q_squared_norm_share'] for r in items),
                        'median_target_tokens': statistics.median(r['target_tokens_including_eos'] for r in items)}
            comparisons.append({'stratum': dict(zip(cfg['strata'], key, strict=True)),
                                'left_cluster': a, 'right_cluster': b,
                                'left': describe(x), 'right': describe(y)})
    comparisons.sort(key=lambda r: (-min(r['left']['samples'], r['right']['samples']),
                                    tuple(str(r['stratum'][k]) for k in cfg['strata']),
                                    r['left_cluster'], r['right_cluster']))
    dest = run / 'signal_analysis_conditioned'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory', 'minimum_samples_per_cluster_per_stratum': minimum,
              'strata_fields': cfg['strata'], 'training_strata': len(groups),
              'matched_cluster_comparisons': len(comparisons), 'comparisons_by_operation': dict(cluster_counts),
              'comparisons': comparisons, 'per_sample_sha256': sha(source), 'config_sha256': sha(CONFIG),
              'script_sha256': sha(Path(__file__)),
              'limitations': ['Descriptive comparison of preexisting clusters, not randomized treatment.',
                  'Matched metadata strata may still differ in exact target tokens, content, task difficulty, and template.',
                  'These comparisons use training data used to fit clusters; they are exploratory.',
                  'Minimum count is a heuristic and does not ensure statistical precision.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CLUSTER_CONDITIONED_SIGNALS_COMPLETE', len(comparisons), json.dumps(dict(cluster_counts)), flush=True)


if __name__ == '__main__':
    main()
