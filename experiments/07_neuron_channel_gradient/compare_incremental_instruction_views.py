#!/usr/bin/env python3
"""Pair original and reworded development outputs for completed conditions."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
METHODS = ('base', 'skill', 'ordinary', 'cluster_weighted', 'stratified_shuffle', 'cluster_weighted_skill')


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('unknown operation')
    root = ROOT / cfg['run_directory']
    dest = root / 'instruction_view_comparisons_v0_1' / args.operation
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    buckets = defaultdict(Counter)
    records, sources = [], {}
    for method in METHODS:
        views, reports = {}, {}
        for view in ('original', 'reworded'):
            folder = root / 'incremental_evaluation' / args.operation / view / method
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
            scores_path = folder / 'scores.jsonl'
            if (summary.get('status') != 'complete_exploratory' or summary.get('operation') != args.operation
                    or summary.get('condition') != method or summary.get('view') != view
                    or summary['scores_sha256'] != sha(scores_path)):
                raise ValueError('invalid source result')
            rows = [json.loads(line) for line in scores_path.read_text(encoding='utf8').splitlines()]
            if len(rows) != 500 or len({r['sample_id'] for r in rows}) != 500:
                raise ValueError('invalid source sample set')
            views[view] = {row['sample_id']: row for row in rows}
            reports[view] = summary
            sources[method + '__' + view] = sha(folder / 'summary.json')
        if set(views['original']) != set(views['reworded']):
            raise ValueError('view sample IDs differ')
        for key in ('source_sha256', 'assignment_sha256', 'config_sha256'):
            if reports['original'][key] != reports['reworded'][key]:
                raise ValueError('view provenance differs: ' + key)
        for key in ('adapter_sha256', 'training_result_sha256'):
            a = reports['original']['provenance'].get(key)
            b = reports['reworded']['provenance'].get(key)
            if a != b:
                raise ValueError('model differs across views: ' + key)
        for sample, a in sorted(views['original'].items()):
            b = views['reworded'][sample]
            if any(a[k] != b[k] for k in ('sample_id', 'pair_id', 'operation', 'task_family')):
                raise ValueError('paired sample metadata differs')
            changes = {}
            for metric in sorted(set(a['metrics']) | set(b['metrics'])):
                x, y = a['metrics'].get(metric), b['metrics'].get(metric)
                bucket = buckets[(method, a['task_family'], metric)]
                bucket['total'] += 1
                bucket['original_unavailable'] += int(not isinstance(x, bool))
                bucket['reworded_unavailable'] += int(not isinstance(y, bool))
                if isinstance(x, bool) and isinstance(y, bool):
                    bucket['both_measured'] += 1
                    bucket['both_match'] += int(x and y)
                    bucket['original_only'] += int(x and not y)
                    bucket['reworded_only'] += int(y and not x)
                    bucket['neither_match'] += int(not x and not y)
                changes[metric] = {'original': x, 'reworded': y}
            records.append({'condition': method, 'sample_id': sample, 'family': a['task_family'], 'metrics': changes})
    path = partial / 'per_sample.jsonl'
    with path.open('x', encoding='utf8', newline='\n') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
    result = []
    for (method, family, metric), count in sorted(buckets.items()):
        both = count['both_measured']
        result.append({'condition': method, 'family': family, 'metric': metric, **dict(count),
                       'net_reworded_minus_original_among_both_measured':
                           (count['reworded_only'] - count['original_only']) / both if both else None})
    report = {'status': 'complete_exploratory', 'operation': args.operation, 'conditions': list(METHODS),
              'samples_per_condition': 500, 'results': result, 'source_summary_sha256': sources,
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)), 'per_sample_sha256': sha(path),
              'limitations': ['Original and reworded views reuse the same materials, not independent test sets.',
                  'Reworded instructions have not received full independent semantic-equivalence review.',
                  'A match is to a narrow candidate reference contract, not general semantic correctness.',
                  'Unparseable fields remain unavailable; paired changes use only jointly measured samples.',
                  'Model generation is greedy and comparisons use a single trained seed.',
                  'Candidate labels and source answers need independent review; no final test is read.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('INSTRUCTION_VIEW_COMPARISON_COMPLETE', args.operation, len(records), flush=True)


if __name__ == '__main__':
    main()
