#!/usr/bin/env python3
"""Write paired results for all completed methods on one operation and view."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import json
import os

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('invalid operation')
    root = ROOT / cfg['run_directory'] / 'incremental_evaluation' / args.operation / args.view
    names = ('base', 'skill', 'ordinary', 'cluster_weighted', 'stratified_shuffle', 'cluster_weighted_skill')
    methods = {}
    for name in names:
        folder = root / name
        path = folder / 'summary.json'
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding='utf8'))
        if (summary['status'] != 'complete_exploratory' or summary['operation'] != args.operation
                or summary['condition'] != name or summary['view'] != args.view
                or summary['scores_sha256'] != sha(folder / 'scores.jsonl')
                or summary['predictions_sha256'] != sha(folder / 'predictions.jsonl')):
            raise ValueError('inconsistent result: ' + name)
        scores = read_jsonl(folder / 'scores.jsonl')
        pred = read_jsonl(folder / 'predictions.jsonl')
        scores = {r['sample_id']: r for r in scores}
        pred = {r['sample_id']: r for r in pred}
        if len(scores) != 500 or set(pred) != set(scores):
            raise ValueError('sample IDs mismatch: ' + name)
        methods[name] = {'summary': summary, 'scores': scores, 'predictions': pred,
                         'summary_sha256': sha(path)}
    if not methods:
        raise ValueError('no completed methods')
    for name, value in methods.items():
        if set(value['scores']) != set(next(iter(methods.values()))['scores']):
            raise ValueError('between-method sample mismatch: ' + name)
    table, pairs, examples = [], [], []
    for name, data in methods.items():
        for family, metrics in sorted(data['summary']['metrics_by_family'].items()):
            for metric, counts in sorted(metrics.items()):
                table.append({'condition': name, 'family': family, 'metric': metric, **counts})
    for left, right in combinations(methods, 2):
        aggregate = defaultdict(Counter)
        selected = set()
        for sample in sorted(methods[left]['scores']):
            a, b = methods[left]['scores'][sample], methods[right]['scores'][sample]
            if any(a[k] != b[k] for k in ('operation', 'task_family', 'pair_id')):
                raise ValueError('paired metadata mismatch')
            for metric in set(a['metrics']) | set(b['metrics']):
                av, bv = a['metrics'].get(metric), b['metrics'].get(metric)
                c = aggregate[(a['task_family'], metric)]
                c['total'] += 1
                c['left_confirmed'] += int(av is True)
                c['right_confirmed'] += int(bv is True)
                c['left_unavailable'] += int(not isinstance(av, bool))
                c['right_unavailable'] += int(not isinstance(bv, bool))
                if isinstance(av, bool) and isinstance(bv, bool):
                    c['both_measured'] += 1
                    c['both_match'] += int(av and bv)
                    c['left_only'] += int(av and not bv)
                    c['right_only'] += int(bv and not av)
                    c['neither_match'] += int(not av and not bv)
                # Keep one concrete example per direction/family/metric for later review.
                if isinstance(av, bool) and isinstance(bv, bool) and av != bv:
                    key = (a['task_family'], metric, av, bv)
                    if key not in selected:
                        selected.add(key)
                        examples.append({'left': left, 'right': right, 'family': a['task_family'], 'metric': metric,
                                         'sample_id': sample, 'left_match': av, 'right_match': bv,
                                         'left_response': methods[left]['predictions'][sample]['response'],
                                         'right_response': methods[right]['predictions'][sample]['response']})
        for (family, metric), counts in sorted(aggregate.items()):
            pairs.append({'left': left, 'right': right, 'family': family, 'metric': metric, **dict(counts),
                          'difference_in_confirmed_per_total': (counts['right_confirmed']-counts['left_confirmed']) / counts['total']})
    report = {'status': 'available_exploratory', 'operation': args.operation, 'view': args.view,
              'methods': list(methods), 'per_condition_family_metric': table, 'paired_comparisons': pairs,
              'examples': examples, 'source_result_hashes': {k: v['summary_sha256'] for k, v in methods.items()},
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'limitations': ['Metrics are task-specific contracts and cannot be aggregated into broad competence.',
                  'Unparseable outputs remain unavailable for individual semantic fields; confirmed/total is not true accuracy.',
                  'Paired views share materials, task families and familiar templates; references remain candidate and need review.',
                  'Examples are selected to illustrate disagreements and are not representative.',
                  'One training seed and comparisons on a previously examined development set are exploratory.']}
    path = root / 'paired_summary.json'
    tmp = path.with_name(path.name + '.partial.' + str(os.getpid()))
    with tmp.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(tmp, path)
    print('INCREMENTAL_PAIRED_SUMMARY', args.operation, args.view, ','.join(methods), len(pairs), flush=True)


if __name__ == '__main__':
    main()
