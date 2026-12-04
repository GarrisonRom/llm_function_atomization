#!/usr/bin/env python3
"""Summarize true batch gradients and AdamW parameter updates by condition."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > 0 else None


def quantiles(values):
    return [float(x) for x in np.quantile(np.asarray(values), [.1, .5, .9])]


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    summaries, comparisons, calibration = [], [], []
    for op in cfg['operations']:
        artifacts = {}
        for condition in cfg['conditions']:
            folder = run / 'training' / condition / op
            result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
            if result.get('status') != 'complete' or result['config_sha256'] != sha(CONFIG):
                raise ValueError('incomplete or mismatched training')
            with (folder / 'train_log.jsonl').open(encoding='utf8') as stream:
                log = [json.loads(line) for line in stream]
            if len(log) != result['optimizer_steps'] or [r['step'] for r in log] != list(range(1, len(log) + 1)):
                raise ValueError('incomplete training telemetry')
            paths = sorted((folder / 'sketches').glob('*.npz'))
            steps, grads, deltas = [], [], []
            for path in paths:
                with np.load(path, allow_pickle=False) as data:
                    steps.extend(data['steps'].tolist())
                    grads.append(data['preclip_gradient'].copy())
                    deltas.append(data['actual_update'].copy())
            if steps != list(range(1, len(log) + 1)):
                raise ValueError('telemetry sketches are incomplete')
            with np.load(folder / 'exact_telemetry_anchors.npz', allow_pickle=False) as data:
                anchors = {int(s): (g.copy(), u.copy()) for s, g, u in zip(data['steps'], data['preclip_gradient'],
                                                                           data['actual_update'], strict=True)}
            artifacts[condition] = {'result': result, 'log': log, 'grads': np.concatenate(grads),
                                    'deltas': np.concatenate(deltas), 'anchors': anchors}
            # Match the trainer's strict threshold definition. Its scale formula
            # includes a small epsilon and can be below 1 for norms just under 1.
            clipped = sum(r['preclip_gradient_l2'] > cfg['clip_threshold'] for r in log)
            if clipped != result['clipped_steps']:
                raise ValueError('clip log mismatch')
            sums = [r['gradient_layer_squared_norm'] for r in log]
            layer = np.asarray(sums, dtype=np.float64)
            layer = layer / np.maximum(layer.sum(axis=1, keepdims=True), 1e-300)
            updates = np.asarray([r['update_layer_squared_norm'] for r in log], dtype=np.float64)
            updates = updates / np.maximum(updates.sum(axis=1, keepdims=True), 1e-300)
            summaries.append({'operation': op, 'condition': condition, 'steps': len(log),
                              'preclip_norm_p10_median_p90': quantiles([r['preclip_gradient_l2'] for r in log]),
                              'actual_update_norm_p10_median_p90': quantiles([r['actual_update_l2'] for r in log]),
                              'clip_fraction': clipped / len(log),
                              'mean_gradient_layer_squared_norm_share': layer.mean(axis=0).tolist(),
                              'mean_update_layer_squared_norm_share': updates.mean(axis=0).tolist(),
                              'sample_mean_training_nll_p10_median_p90': quantiles([r['sample_mean_nll'] for r in log]),
                              'training_seconds': result['train_seconds'], 'trainable_parameters': result['trainable_parameters'],
                              'result_sha256': sha(folder / 'result.json'), 'log_sha256': sha(folder / 'train_log.jsonl')})
        for left, right in combinations(cfg['conditions'], 2):
            a, b = artifacts[left], artifacts[right]
            for key in ('training_order_sha256', 'data_sha256', 'initial_adapter_sha256', 'coordinate_sha256'):
                if a['result'][key] != b['result'][key]:
                    raise ValueError('unmatched conditions: ' + key)
            if any(x['sample_ids'] != y['sample_ids'] for x, y in zip(a['log'], b['log'], strict=True)):
                raise ValueError('per-step sample order mismatch')
            grad_cos = [cosine(x, y) for x, y in zip(a['grads'], b['grads'], strict=True)]
            update_cos = [cosine(x, y) for x, y in zip(a['deltas'], b['deltas'], strict=True)]
            if None in grad_cos or None in update_cos:
                raise ValueError('zero gradient or update sketch')
            exact_rows = []
            for step in sorted(a['anchors']):
                if step not in b['anchors']:
                    raise ValueError('anchor steps mismatch')
                row = {'step': step, 'same_starting_state': step == 1}
                for index, kind, sketches in ((0, 'gradient', (a['grads'], b['grads'])),
                                               (1, 'actual_update', (a['deltas'], b['deltas']))):
                    exact = cosine(a['anchors'][step][index], b['anchors'][step][index])
                    approx = cosine(sketches[0][step - 1], sketches[1][step - 1])
                    error = abs(exact - approx) if exact is not None and approx is not None else None
                    row[kind + '_exact_cosine'] = exact
                    row[kind + '_sketched_cosine'] = approx
                    row[kind + '_sketch_absolute_error'] = error
                    if error is not None:
                        calibration.append(error)
                exact_rows.append(row)
            comparisons.append({'operation': op, 'left': left, 'right': right, 'steps': len(grad_cos),
                                'gradient_sketch_cosine_p10_median_p90': quantiles(grad_cos),
                                'actual_update_sketch_cosine_p10_median_p90': quantiles(update_cos),
                                'exact_anchor_comparisons': exact_rows})
    dest = run / 'training_analysis'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory', 'conditions': summaries, 'paired_trajectories': comparisons,
              'finite_anchor_sketch_abs_error_p50_p95_max': [float(np.median(calibration)),
                                                              float(np.quantile(calibration, .95)), float(max(calibration))],
              'finite_anchor_comparisons': len(calibration), 'config_sha256': sha(CONFIG),
              'script_sha256': sha(Path(__file__)),
              'limitations': cfg['limitations'] + [
                  'Matching sample order across different training runs does not hold later model states or optimizer histories fixed.',
                  'Only the first update starts from a shared model and fresh optimizer; later comparisons describe diverging trajectories.',
                  'Finite exact anchors calibrate CountSketch only at those selected steps, not every step.',
                  'Raw gradient and actual AdamW update are different objects; both are reported.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CLUSTER_TRAINING_ANALYSIS_COMPLETE', len(summaries), len(comparisons), flush=True)


if __name__ == '__main__':
    main()
