#!/usr/bin/env python3
"""Summarize completed single-seed weighting runs and paired candidate-dev outcomes."""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import train_function_gradient_weighting_v0_2 as training

BASE = training.DEST
OPS = ('produce', 'judge', 'choose', 'change')
CONDITIONS = ('ordinary', 'alignment', 'shuffle')
SEED = 20261117


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def predictions(path):
    values = training.read(path)
    by_id = {r['sample_id']: r for r in values}
    if len(values) != len(by_id) or any(not isinstance(r['score']['proxy_success'], bool) for r in values):
        raise ValueError('invalid prediction records: ' + str(path))
    return by_id


def paired(left, right):
    if set(left) != set(right):
        raise ValueError('paired prediction IDs differ')
    results = collections.defaultdict(collections.Counter)
    for key, a in left.items():
        b = right[key]
        if (a['task_kind'], a['language']) != (b['task_kind'], b['language']):
            raise ValueError('paired sample metadata differs')
        x, y = a['score']['proxy_success'], b['score']['proxy_success']
        event = 'both' if x and y else 'left_only' if x else 'right_only' if y else 'neither'
        for group in ('all', 'task:' + a['task_kind'], 'language:' + a['language']):
            results[group][event] += 1
    output = {}
    for group, counter in sorted(results.items()):
        record = {key: counter[key] for key in ('both', 'left_only', 'right_only', 'neither')}
        record['net_left_minus_right'] = record['left_only'] - record['right_only']
        output[group] = record
    return output


def summarize_gradients(path, source):
    groups = collections.defaultdict(lambda: {'n': 0, 'cosine_n': 0, 'cosine_sum': 0.0,
        'cosine_negative': 0, 'raw_sum': 0.0, 'assigned_sum': 0.0, 'weight_sum': 0.0,
        'weight_changed': 0, 'weight_min': None, 'weight_max': None})
    totals = collections.Counter()
    with path.open(encoding='utf8') as handle:
        for line in handle:
            rec = json.loads(line)
            totals.update(rec['diagnostic_counts'])
            for detail in rec['weights']:
                row = source[detail['sample_id']]
                if row['operation'] != detail['operation']:
                    raise ValueError('weight record/source operation mismatch')
                for key in (row['operation'], row['operation'] + '/' + row['task_kind'],
                            row['operation'] + '/language:' + row['language']):
                    group = groups[key]
                    group['n'] += 1
                    value = detail['cosine']
                    if value is not None:
                        if not math.isfinite(value) or not -1 <= value <= 1:
                            raise ValueError('invalid cosine')
                        group['cosine_n'] += 1
                        group['cosine_sum'] += value
                        group['cosine_negative'] += int(value < 0)
                    group['raw_sum'] += detail['raw_alignment_weight']
                    group['assigned_sum'] += detail['assigned_raw_weight']
                    weight = detail['normalized_weight']
                    group['weight_sum'] += weight
                    group['weight_changed'] += int(abs(weight - 1.0) > 1e-8)
                    group['weight_min'] = weight if group['weight_min'] is None else min(group['weight_min'], weight)
                    group['weight_max'] = weight if group['weight_max'] is None else max(group['weight_max'], weight)
    for group in groups.values():
        group['mean_cosine'] = group['cosine_sum'] / group['cosine_n'] if group['cosine_n'] else None
        group['mean_raw'] = group['raw_sum'] / group['n']
        group['mean_assigned_raw'] = group['assigned_sum'] / group['n']
        group['mean_normalized_weight'] = group['weight_sum'] / group['n']
    return {'diagnostic_counts': dict(totals), 'groups': dict(sorted(groups.items()))}


def main():
    cfg = load(training.CONFIG)
    queue_path = BASE / 'queue_complete.json'
    queue = load(queue_path)
    if queue['status'] != 'complete':
        raise ValueError('queue incomplete')
    manifest, train, refs, _ = training.checked_inputs(cfg)
    source = {r['sample_id']: r for r in train + refs}
    data = ROOT / cfg['data_directory']
    predictions_by_condition = {}
    report = {'status': 'complete', 'seed': SEED, 'config_sha256': training.sha(training.CONFIG),
        'queue_sha256': training.sha(queue_path), 'data_manifest_sha256': training.sha(BASE / 'data/manifest.json'),
        'data': {k: manifest[k] for k in ('source_count', 'train_count', 'reference_count',
            'excluded_nonreference_count', 'train_by_operation', 'train_by_task', 'reference_by_task')},
        'matched_training': queue['matched_fields'], 'conditions': {}, 'paired_auto_proxy': {},
        'limitations': cfg['limitations'] + [
            'Paired proxy outcomes reuse the same candidate-dev questions and do not show independent training reproducibility.',
            'References and explanations have not all been independently checked by humans.',
            'Agreement with a reference direction does not identify the causal mechanism of a result.',
            'The weighting logs omit operation groups with only one sample, whose normalized weight is necessarily one.',
            'Reference PPL measures predictability of fixed references; it is not a human-likeness or correctness score.']}
    dev_by_op = {}
    for op in OPS:
        dev_by_op[op] = {r['sample_id']: r for r in training.read(data / f'{op}_candidate_validation.jsonl')}
    for condition in CONDITIONS:
        name = f'{condition}_seed{SEED}'
        trained_path = BASE / 'adapters' / name / 'result.json'
        trained = load(trained_path)
        summary = load(BASE / 'summaries' / (name + '.json'))
        ppl_path = BASE / 'ppl' / name / 'summary.json'
        ppl = load(ppl_path)
        if (trained['status'] != 'complete' or trained['intervention_config_sha256'] != training.sha(training.CONFIG)
                or summary['training_result_sha256'] != training.sha(trained_path)
                or ppl['source_training_result_sha256'] != training.sha(trained_path)
                or ppl['config_sha256'] != training.sha(training.CONFIG)
                or ppl['per_sample_sha256'] != training.sha(ppl_path.parent / 'per_sample.jsonl')):
            raise ValueError('training/evaluation provenance mismatch: ' + name)
        predictions_by_condition[condition] = {}
        op_groups = {}
        for op in OPS:
            pred_path = BASE / 'evaluation' / op / name / 'predictions.jsonl'
            metrics_path = pred_path.parent / 'metrics.json'
            group = summary['groups'][op]
            if group['prediction_sha256'] != training.sha(pred_path) or group['metrics_sha256'] != training.sha(metrics_path):
                raise ValueError('evaluation hash mismatch: ' + name + '/' + op)
            pred = predictions(pred_path)
            if set(pred) != set(dev_by_op[op]):
                raise ValueError('development prediction IDs mismatch')
            if sum(r['score']['proxy_success'] for r in pred.values()) != group['overall']['old_proxy_success']:
                raise ValueError('proxy totals mismatch')
            predictions_by_condition[condition][op] = pred
            op_groups[op] = {'overall': group['overall'], 'tasks': group['tasks'],
                             'generation_cost': group['generation_cost']}
        report['conditions'][condition] = {'training': {key: trained[key] for key in (
            'train_samples', 'reference_samples', 'examples_seen', 'optimizer_steps', 'clipped_steps',
            'training_seconds_excluding_load_and_save', 'diagnostic_wall_seconds', 'diagnostic_counts',
            'max_allocated_gpu_gib', 'max_reserved_gpu_gib', 'initial_trainable_parameters_sha256',
            'training_order_sha256')}, 'development_groups': op_groups,
            'reference_ppl': [row for row in ppl['groups'] if row['group_type'] in ('operation', 'task')],
            'gradient_weighting': summarize_gradients(BASE / 'adapters' / name / 'train_log.jsonl', source)}
    for left, right in (('alignment', 'ordinary'), ('alignment', 'shuffle'), ('shuffle', 'ordinary')):
        report['paired_auto_proxy'][left + '_minus_' + right] = {
            op: paired(predictions_by_condition[left][op], predictions_by_condition[right][op]) for op in OPS}
    analysis = BASE / 'analysis_v0_1'
    if analysis.exists():
        raise FileExistsError(analysis)
    analysis.mkdir(parents=True)
    out = analysis / 'summary.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    with (analysis / 'paired_examples.jsonl').open('x', encoding='utf8', newline='\n') as handle:
        for op in OPS:
            for event in ('alignment_only', 'ordinary_only'):
                a = predictions_by_condition['alignment'][op]
                b = predictions_by_condition['ordinary'][op]
                ids = sorted(key for key in a if a[key]['score']['proxy_success'] != b[key]['score']['proxy_success']
                             and a[key]['score']['proxy_success'] == (event == 'alignment_only'))
                if not ids:
                    continue
                key = ids[0]
                row = dev_by_op[op][key]
                record = {'operation': op, 'event_under_automatic_proxy': event, 'sample_id': key,
                    'task_kind': row['task_kind'], 'language': row['language'], 'instruction': row['instruction'],
                    'reference': row['target'], 'alignment_output': a[key]['final_output'],
                    'alignment_score': a[key]['score'], 'ordinary_output': b[key]['final_output'],
                    'ordinary_score': b[key]['score'], 'note': 'Selected after scoring; not independent or human reviewed.'}
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    print('FUNCTION_WEIGHT_ANALYSIS_COMPLETE', str(out), training.sha(out), flush=True)


if __name__ == '__main__':
    main()
