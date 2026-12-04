#!/usr/bin/env python3
"""Compare paired, narrow development metrics for cluster-guided conditions."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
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
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    evaluations = {}
    provenance = {}
    for condition in cfg['conditions']:
        folder = run / 'evaluation' / condition
        report = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
        if report['status'] != 'candidate_contract_evaluation_not_human_reviewed':
            raise ValueError('invalid evaluation status')
        path = folder / 'per_sample.jsonl'
        if sha(path) != report['per_sample_sha256']:
            raise ValueError('evaluation data hash mismatch')
        rows = read_jsonl(path)
        evaluations[condition] = {r['sample_id']: r for r in rows}
        if len(rows) != 2600 or len(evaluations[condition]) != len(rows):
            raise ValueError('invalid sample count')
        provenance[condition] = {'summary_sha256': sha(folder / 'summary.json'), 'per_sample_sha256': sha(path),
                                 'predictions_sha256': report['predictions_sha256']}
    first = evaluations[cfg['conditions'][0]]
    for condition, rows in evaluations.items():
        if set(rows) != set(first):
            raise ValueError('paired evaluation sample IDs differ: ' + condition)
        for sample in first:
            if any(rows[sample][key] != first[sample][key] for key in ('operation', 'task_family', 'pair_id')):
                raise ValueError('paired evaluation metadata differ')
    comparisons = [('ordinary', 'cluster_weighted'), ('ordinary', 'stratified_shuffle'),
                   ('stratified_shuffle', 'cluster_weighted')]
    aggregate = defaultdict(lambda: {'eligible_samples': 0, 'both_measured': 0, 'both_match': 0,
                                     'only_left_matches': 0, 'only_right_matches': 0,
                                     'neither_matches': 0, 'unavailable_either': 0})
    examples = defaultdict(list)
    for sample, base in first.items():
        keys = set().union(*(evaluations[c][sample]['metrics'] for c in cfg['conditions']))
        for metric in keys:
            for left, right in comparisons:
                a = evaluations[left][sample]['metrics'].get(metric)
                b = evaluations[right][sample]['metrics'].get(metric)
                key = (left, right, base['operation'], base['task_family'], metric)
                value = aggregate[key]
                value['eligible_samples'] += 1
                if not isinstance(a, bool) or not isinstance(b, bool):
                    value['unavailable_either'] += 1
                    continue
                value['both_measured'] += 1
                name = ('both_match' if a and b else 'only_left_matches' if a else
                        'only_right_matches' if b else 'neither_matches')
                value[name] += 1
                if a != b and len(examples[(left, right, base['operation'], base['task_family'], metric, name)]) < 3:
                    examples[(left, right, base['operation'], base['task_family'], metric, name)].append(sample)
    result_rows = []
    for key, value in sorted(aggregate.items()):
        left, right, op, family, metric = key
        n = value['both_measured']
        result_rows.append({'left': left, 'right': right, 'operation': op, 'task_family': family, 'metric': metric,
                            **value, 'paired_difference_on_both_measured':
                                (value['only_right_matches'] - value['only_left_matches']) / n if n else None})
    example_rows = [{'left': k[0], 'right': k[1], 'operation': k[2], 'task_family': k[3], 'metric': k[4],
                     'direction': k[5], 'sample_ids': v} for k, v in sorted(examples.items())]
    dest = run / 'evaluation_comparison'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory', 'samples_per_condition': len(first),
              'comparisons': result_rows, 'example_ids': example_rows, 'provenance': provenance,
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'limitations': cfg['limitations'] + [
                  'Only narrow contract checks are scored; missing outputs are not automatically semantically incorrect.',
                  'Natural-language reason semantics are not evaluated.',
                  'Pair-level counts are not independent when multiple views share source material.',
                  'Paired score differences describe one trained model per condition and do not estimate seed variance.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CLUSTER_EVALUATION_COMPARISON_COMPLETE', len(result_rows), 'strata', flush=True)


if __name__ == '__main__':
    main()
