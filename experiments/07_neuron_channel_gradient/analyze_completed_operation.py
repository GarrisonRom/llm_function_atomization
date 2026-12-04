#!/usr/bin/env python3
"""Describe a completed operation's matched training trajectories and exact anchors."""
import argparse
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / scale) if scale else None


def quantiles(values):
    return [float(v) for v in np.quantile(values, [.1, .5, .9])]


def load(folder, condition, op, cfg):
    result_path = folder / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf8'))
    if (result.get('status') != 'complete' or result.get('condition') != condition or result.get('operation') != op
            or result['config_sha256'] != sha(CONFIG)):
        raise ValueError('incomplete or inconsistent result: ' + str(folder))
    with (folder / 'train_log.jsonl').open(encoding='utf8') as stream:
        log = [json.loads(line) for line in stream]
    if [r['step'] for r in log] != list(range(1, result['optimizer_steps'] + 1)):
        raise ValueError('missing training logs')
    sketches, steps, updates = [], [], []
    for path in sorted((folder / 'sketches').glob('*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            steps.extend(archive['steps'].tolist())
            sketches.append(archive['preclip_gradient'].copy())
            updates.append(archive['actual_update'].copy())
    if steps != list(range(1, len(log) + 1)):
        raise ValueError('missing sketch steps')
    with np.load(folder / 'exact_telemetry_anchors.npz', allow_pickle=False) as archive:
        anchors = {int(s): (g.copy(), u.copy()) for s, g, u in zip(archive['steps'],
            archive['preclip_gradient'], archive['actual_update'], strict=True)}
    if sorted(anchors) != result['exact_anchor_steps']:
        raise ValueError('missing exact anchors')
    return {'result': result, 'log': log, 'grad': np.concatenate(sketches), 'update': np.concatenate(updates),
            'anchors': anchors, 'result_sha256': sha(result_path), 'log_sha256': sha(folder / 'train_log.jsonl')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('unknown operation')
    root = ROOT / cfg['run_directory']
    models = {c: load(root / 'training' / c / args.operation, c, args.operation, cfg) for c in cfg['conditions']}
    for key in ('data_sha256', 'initial_adapter_sha256', 'training_order_sha256', 'coordinate_sha256',
                'optimizer_steps', 'target_tokens_seen'):
        if len({x['result'][key] for x in models.values()}) != 1:
            raise ValueError('conditions are not matched on ' + key)
    first = models[cfg['conditions'][0]]['log']
    for name, value in models.items():
        if any(a['sample_ids'] != b['sample_ids'] for a, b in zip(first, value['log'], strict=True)):
            raise ValueError('sample order mismatch: ' + name)
    summaries, comparisons, errors = [], [], []
    for condition, model in models.items():
        log = model['log']
        blocks = ('q_A', 'q_B', 'v_A', 'v_B')
        def shares(key):
            return {block: float(np.mean([r[key][block] / sum(r[key].values()) for r in log])) for block in blocks}
        summaries.append({'condition': condition, 'steps': len(log), 'clipped_steps': model['result']['clipped_steps'],
            'training_seconds': model['result']['train_seconds'],
            'preclip_gradient_norm_p10_median_p90': quantiles([r['preclip_gradient_l2'] for r in log]),
            'update_norm_p10_median_p90': quantiles([r['actual_update_l2'] for r in log]),
            'update_vs_negative_gradient_cosine_p10_median_p90': quantiles([r['update_vs_negative_gradient_cosine'] for r in log]),
            'gradient_block_mean_per_step_share': shares('gradient_qv_ab_squared_norm'),
            'update_block_mean_per_step_share': shares('update_qv_ab_squared_norm'),
            'result_sha256': model['result_sha256'], 'log_sha256': model['log_sha256']})
    for left, right in combinations(cfg['conditions'], 2):
        a, b = models[left], models[right]
        gradient = [cosine(x, y) for x, y in zip(a['grad'], b['grad'], strict=True)]
        update = [cosine(x, y) for x, y in zip(a['update'], b['update'], strict=True)]
        if any(x is None for x in gradient + update):
            raise ValueError('zero gradient or update in sketch')
        anchors = []
        for step in sorted(a['anchors']):
            if step not in b['anchors']:
                raise ValueError('different anchor steps')
            row = {'step': step, 'same_initial_model_and_fresh_optimizer': step == 1}
            for index, name in enumerate(('gradient', 'update')):
                exact = cosine(a['anchors'][step][index], b['anchors'][step][index])
                approx = gradient[step-1] if name == 'gradient' else update[step-1]
                if exact is None:
                    raise ValueError('zero exact vector')
                error = abs(exact-approx)
                row[name + '_exact_cosine'] = exact
                row[name + '_sketch_cosine'] = approx
                row[name + '_absolute_error'] = error
                errors.append(error)
            anchors.append(row)
        segments = []
        n = len(gradient)
        for label, start, end in (('early', 0, n // 3), ('middle', n // 3, 2*n // 3), ('late', 2*n // 3, n)):
            segments.append({'phase': label, 'steps': [start+1, end],
                             'gradient_sketch_cosine_p10_median_p90': quantiles(gradient[start:end]),
                             'update_sketch_cosine_p10_median_p90': quantiles(update[start:end])})
        comparisons.append({'left': left, 'right': right, 'steps': n,
                            'gradient_sketch_cosine_p10_median_p90': quantiles(gradient),
                            'update_sketch_cosine_p10_median_p90': quantiles(update),
                            'phases': segments, 'exact_anchor_comparisons': anchors})
    dest = root / 'incremental_analysis' / args.operation / 'training_trajectory'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory', 'operation': args.operation, 'conditions': summaries,
              'comparisons': comparisons, 'finite_anchor_error_count': len(errors),
              'finite_anchor_abs_error_p50_p95_max': [float(np.median(errors)), float(np.quantile(errors, .95)), float(max(errors))],
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'limitations': ['The same batch order does not keep later model states or AdamW history fixed.',
                  'Only step 1 begins at the same state and fresh optimizer; later steps describe diverged trajectories.',
                  'Sketched cosine accuracy is calibrated at only three exact anchors per pair.',
                  'One seed and one task distribution do not establish statistical or out-of-distribution robustness.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('INCREMENTAL_TRAJECTORY_COMPLETE', args.operation, json.dumps({'conditions': summaries,
          'comparisons': comparisons, 'finite_anchor_abs_error_p50_p95_max': report['finite_anchor_abs_error_p50_p95_max']}), flush=True)


if __name__ == '__main__':
    main()
