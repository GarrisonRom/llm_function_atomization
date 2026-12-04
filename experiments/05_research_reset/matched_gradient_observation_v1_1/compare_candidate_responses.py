#!/usr/bin/env python3
"""Compare two candidate evaluations on exactly paired, source-grouped rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_run(folder):
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    detail = folder / 'per_sample.jsonl'
    if summary.get('status') != 'candidate_contract_evaluation_not_human_reviewed' or sha(detail) != summary.get('per_sample_sha256'):
        raise ValueError('candidate evaluation output mismatch')
    rows = {}
    with detail.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            sample = row['sample_id']
            if sample in rows:
                raise ValueError('duplicate evaluation sample')
            rows[sample] = row
    if len(rows) != summary['samples']:
        raise ValueError('candidate evaluation row count mismatch')
    return summary, rows


def roots(rows):
    parent = list(range(len(rows)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    known = {}
    for index, row in enumerate(rows):
        groups = row.get('group_keys')
        material = row.get('material_sha256')
        if (not isinstance(groups, list) or not all(isinstance(x, str) and x for x in groups)
                or not isinstance(material, str) or not material):
            raise ValueError('source groups or material hash unavailable')
        for key in ['group:' + group for group in groups] + ['material:' + material]:
            if key in known:
                union(index, known[key])
            else:
                known[key] = index
    return [find(i) for i in range(len(rows))]


def quantile(sorted_values, p):
    position = (len(sorted_values) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (position - lo) * (sorted_values[hi] - sorted_values[lo])


def paired_summary(items, replicates, seed):
    counts = Counter()
    group_counts = defaultdict(lambda: [0, 0])
    for cluster, a, b in items:
        counts['total'] += 1
        counts['a_confirmed_match'] += int(a is True)
        counts['b_confirmed_match'] += int(b is True)
        counts['a_unavailable'] += int(a is None)
        counts['b_unavailable'] += int(b is None)
        if a is None or b is None:
            counts['paired_unavailable'] += 1
            continue
        if not isinstance(a, bool) or not isinstance(b, bool):
            raise ValueError('invalid evaluation metric')
        counts['both_measured'] += 1
        counts['both_match' if a and b else 'a_only' if a else 'b_only' if b else 'neither_matches'] += 1
        group_counts[cluster][0] += int(b) - int(a)
        group_counts[cluster][1] += 1
    result = {name: counts[name] for name in ('total', 'a_confirmed_match', 'b_confirmed_match',
              'a_unavailable', 'b_unavailable', 'paired_unavailable', 'both_measured',
              'both_match', 'a_only', 'b_only', 'neither_matches')}
    result['source_clusters_all_rows'] = len({cluster for cluster, _, _ in items})
    result['source_clusters_both_measured'] = len(group_counts)
    result['confirmed_match_rate_a_all_rows'] = counts['a_confirmed_match'] / counts['total']
    result['confirmed_match_rate_b_all_rows'] = counts['b_confirmed_match'] / counts['total']
    if not counts['both_measured']:
        result['paired_difference_b_minus_a_both_measured'] = None
        result['cluster_bootstrap_95pct_interval'] = None
        return result
    result['paired_difference_b_minus_a_both_measured'] = (counts['b_only'] - counts['a_only']) / counts['both_measured']
    if len(group_counts) < 2:
        result['cluster_bootstrap_95pct_interval'] = None
        return result
    groups = list(group_counts.values())
    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        sampled = rng.choices(groups, k=len(groups))
        numerator = sum(value[0] for value in sampled)
        denominator = sum(value[1] for value in sampled)
        estimates.append(numerator / denominator)
    estimates.sort()
    result['cluster_bootstrap_95pct_interval'] = [quantile(estimates, .025), quantile(estimates, .975)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True)
    parser.add_argument('--b', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--bootstrap-replicates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261118)
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        raise ValueError('at least 100 exploratory bootstrap replicates are required')
    summary_a, a = read_run(args.a)
    summary_b, b = read_run(args.b)
    if (summary_a['references_sha256'] != summary_b['references_sha256']
            or summary_a['evaluator_sha256'] != summary_b['evaluator_sha256'] or set(a) != set(b)):
        raise ValueError('evaluations do not share references, evaluator and sample IDs')
    fields = ('pair_id', 'split', 'task_family', 'operation', 'source_dataset', 'language', 'material_sha256')
    ids = sorted(a)
    for sample in ids:
        if (any(a[sample].get(key) != b[sample].get(key) for key in fields)
                or sorted(a[sample].get('group_keys', [])) != sorted(b[sample].get('group_keys', []))
                or set(a[sample]['metrics']) != set(b[sample]['metrics'])):
            raise ValueError('mismatched evaluation metadata or metric contract')
    cluster_ids = roots([a[sample] for sample in ids])
    grouped = defaultdict(list)
    for sample, cluster in zip(ids, cluster_ids, strict=True):
        row = a[sample]
        strata = ((row['split'], row['task_family'], row['operation']),
                  (row['split'], row['task_family'], row['operation'], row['source_dataset'], row['language']))
        for stratum in strata:
            for metric, value in row['metrics'].items():
                grouped[(*stratum, metric)].append((cluster, value, b[sample]['metrics'][metric]))
    results = []
    for key, items in sorted(grouped.items()):
        derived_seed = int(hashlib.sha256((str(args.seed) + '|' + json.dumps(key, ensure_ascii=True)).encode()).hexdigest()[:16], 16)
        results.append({'keys': list(key), **paired_summary(items, args.bootstrap_replicates, derived_seed)})
    out = args.output_directory.resolve()
    partial = out.with_name(out.name + '.partial')
    if out.exists() or partial.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True)
    report = {'status': 'paired_candidate_comparison_not_causal', 'samples': len(ids),
              'a_summary_sha256': sha(args.a / 'summary.json'), 'b_summary_sha256': sha(args.b / 'summary.json'),
              'comparison_script_sha256': sha(Path(__file__)), 'bootstrap_replicates': args.bootstrap_replicates,
              'seed': args.seed, 'cluster_definition': 'connected components of known group keys and exact material hashes',
              'summary': results,
              'limitations': ['Exploratory sample bootstrap reflects only recorded source clustering for these fixed model outputs.',
                              'One training seed does not estimate variation across model training runs.',
                              'Near duplicates, unrecorded source relationships and pretraining exposure remain possible.',
                              'Unavailable metrics are reported separately and excluded from the paired difference.',
                              'Confirmed matches on all rows are lower bounds on assessable matches, not semantic correctness.',
                              'Source references and automatic labels remain unreviewed candidates.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, out)
    print(json.dumps({'status': report['status'], 'samples': len(ids), 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
