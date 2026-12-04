#!/usr/bin/env python3
"""Read-only, per-seed summary of the completed SCM 2x2 development experiment.

Outputs JSON to stdout. Counts for the same evaluation questions across training
seeds are not independent question samples. See the project protocol for limits.
"""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/scm_method_factorial_v0_1.json'
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'
CONDITIONS = ('token_clip', 'token_no_clip', 'sample_clip', 'sample_no_clip')
OPERATIONS = ('produce', 'judge', 'choose', 'change')
PAIRS = (('token_clip', 'token_no_clip'), ('sample_clip', 'sample_no_clip'),
         ('sample_clip', 'token_clip'), ('sample_no_clip', 'token_no_clip'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def predictions(path):
    result = {}
    with path.open(encoding='utf8') as handle:
        for line in handle:
            row = json.loads(line)
            if row['sample_id'] in result:
                raise ValueError('duplicate prediction ID: ' + str(path))
            if not isinstance(row['score']['proxy_success'], bool):
                raise ValueError('proxy success must be a Boolean')
            result[row['sample_id']] = row
    return result


def paired(left, right):
    if set(left) != set(right):
        raise ValueError('paired evaluation sample IDs differ')
    groups = collections.defaultdict(collections.Counter)
    for sample_id, a in left.items():
        b = right[sample_id]
        if (a['task_kind'], a['language']) != (b['task_kind'], b['language']):
            raise ValueError('paired evaluation task or language differs')
        x, y = a['score']['proxy_success'], b['score']['proxy_success']
        outcome = 'both' if x and y else 'left_only' if x else 'right_only' if y else 'neither'
        groups['all'][outcome] += 1
        groups['task:' + a['task_kind']][outcome] += 1
    out = {}
    for group, counts in groups.items():
        counts = {key: counts[key] for key in ('both', 'left_only', 'right_only', 'neither')}
        counts['net_left_minus_right'] = counts['left_only'] - counts['right_only']
        out[group] = counts
    return out


def main():
    cfg = read_json(CONFIG)
    state = read_json(BASE / 'run_control/state.json')
    if state['status'] != 'complete' or len(state['completed']) != state['planned_stages']:
        raise ValueError('full queue has not completed')
    manifest_path = ROOT / cfg['data_directory'] / 'manifest.json'
    manifest = read_json(manifest_path)
    if manifest['sample_sha256'] != digest(ROOT / cfg['data_directory'] / 'mixed_candidate_train.jsonl'):
        raise ValueError('training data checksum mismatch')
    report = {'status': state['status'], 'completed_stages': len(state['completed']),
              'planned_stages': state['planned_stages'], 'config_sha256': digest(CONFIG),
              'data_sha256': manifest['sample_sha256'], 'runs': {}, 'pairs_by_seed': {},
              'limitations': [
                  'Development-set auto proxy, not independently human-validated overall quality.',
                  'Natural-language rationale semantics are not evaluated.',
                  'Three training seeds share the same evaluation set.',
                  'PPL measures predictability of fixed references, not correctness or human-likeness.',
                  'Configuration effects do not identify gradient-mediated causal mechanisms.',
                  'Q/V detailed gradient telemetry is systematically sampled at window ends.',
              ]}
    all_train_script, all_scorer = set(), set()
    for seed in cfg['seeds']:
        per_run, per_pred, orders = {}, {}, set()
        for condition in CONDITIONS:
            label = f'{condition}_seed{seed}'
            train_path = BASE / 'adapters' / label / 'result.json'
            train = read_json(train_path)
            summary = read_json(BASE / 'summaries' / f'{label}.json')
            ppl = read_json(BASE / 'ppl' / label / 'summary.json')
            if (train['status'] != 'complete' or train['seed'] != seed or
                    train['intervention'] != condition or train['data_sha256'] != manifest['sample_sha256'] or
                    train['data_manifest_sha256'] != digest(manifest_path) or
                    train['intervention_config_sha256'] != digest(CONFIG) or
                    summary['training_result_sha256'] != digest(train_path) or
                    ppl['source_training_result_sha256'] != digest(train_path) or
                    ppl['config_sha256'] != digest(CONFIG) or
                    ppl['per_sample_sha256'] != digest(BASE / 'ppl' / label / 'per_sample.jsonl')):
                raise ValueError('run provenance mismatch: ' + label)
            orders.add(train['training_order_sha256'])
            all_train_script.add(train['training_script_sha256'])
            all_scorer.add(summary['reassessment_scorer_sha256'])
            per_pred[condition], groups = {}, {}
            for op in OPERATIONS:
                val = ROOT / cfg['data_directory'] / f'{op}_candidate_validation.jsonl'
                if digest(val) != manifest['files'][val.name]['sha256']:
                    raise ValueError('candidate validation checksum mismatch: ' + str(val))
                path = BASE / 'evaluation' / op / label / 'predictions.jsonl'
                metrics = BASE / 'evaluation' / op / label / 'metrics.json'
                group = summary['groups'][op]
                if group['prediction_sha256'] != digest(path) or group['metrics_sha256'] != digest(metrics):
                    raise ValueError('evaluation checksum mismatch: ' + label + '/' + op)
                pred = predictions(path)
                ids = {json.loads(line)['sample_id'] for line in val.read_text(encoding='utf8').splitlines() if line.strip()}
                if set(pred) != ids:
                    raise ValueError('prediction IDs do not match dev data: ' + label + '/' + op)
                if sum(r['score']['proxy_success'] for r in pred.values()) != group['overall']['old_proxy_success']:
                    raise ValueError('prediction and summary counts differ: ' + label + '/' + op)
                per_pred[condition][op] = pred
                groups[op] = {'overall': group['overall'], 'tasks': group['tasks']}
            per_run[condition] = {'groups': groups,
                'reference_ppl_groups': [x for x in ppl['groups'] if x['group_type'] in ('operation', 'task')],
                'training': {k: train[k] for k in ('optimizer_steps', 'clipped_steps',
                    'training_seconds_excluding_load_including_checkpoints', 'max_allocated_gpu_gib',
                    'training_order_sha256')}}
        if len(orders) != 1:
            raise ValueError('training order differs within seed ' + str(seed))
        report['runs'][str(seed)] = per_run
        report['pairs_by_seed'][str(seed)] = {
            left + '_minus_' + right: {op: paired(per_pred[left][op], per_pred[right][op]) for op in OPERATIONS}
            for left, right in PAIRS}
    if len(all_train_script) != 1 or len(all_scorer) != 1:
        raise ValueError('training or assessment scorer script hash differs across conditions')
    report['train_script_sha256'] = next(iter(all_train_script))
    report['reassessment_scorer_sha256'] = next(iter(all_scorer))
    print(json.dumps(report, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
