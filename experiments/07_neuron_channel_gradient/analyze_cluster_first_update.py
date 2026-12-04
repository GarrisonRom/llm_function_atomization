#!/usr/bin/env python3
"""Compare the first exact optimizer update under two fixed training policies."""
from hashlib import sha256
from pathlib import Path
import argparse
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
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--operation', required=True)
    ap.add_argument('--right', default='cluster_weighted')
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations'] or args.right not in cfg['conditions'] or args.right == 'ordinary':
        raise ValueError('invalid comparison')
    run = ROOT / cfg['run_directory']
    items = []
    for condition in ('ordinary', args.right):
        folder = run / 'training' / condition / args.operation
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        if result['status'] != 'complete' or result['config_sha256'] != sha(CONFIG):
            raise ValueError('incomplete training condition')
        with (folder / 'train_log.jsonl').open(encoding='utf8') as stream:
            first = json.loads(next(stream))
        with np.load(folder / 'exact_telemetry_anchors.npz', allow_pickle=False) as anchors:
            indices = [i for i, value in enumerate(anchors['steps']) if int(value) == 1]
            if len(indices) != 1:
                raise ValueError('missing first-step exact anchor')
            i = indices[0]
            grad, update = anchors['preclip_gradient'][i].copy(), anchors['actual_update'][i].copy()
        snapshot = folder / 'checkpoints/step_0000/adapter/adapter_model.safetensors'
        items.append({'result': result, 'first': first, 'grad': grad, 'update': update,
                      'initial_snapshot_sha256': sha(snapshot), 'result_sha256': sha(folder / 'result.json')})
    a, b = items
    for key in ('training_order_sha256', 'data_sha256', 'initial_adapter_sha256', 'coordinate_sha256'):
        if a['result'][key] != b['result'][key]:
            raise ValueError('mismatched training provenance: ' + key)
    if a['initial_snapshot_sha256'] != b['initial_snapshot_sha256'] or a['first']['sample_ids'] != b['first']['sample_ids']:
        raise ValueError('mismatched first-step initialization or batch')
    dest = run / 'first_update_analysis' / (args.operation + '_' + args.right)
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    fields = ('sample_ids', 'sample_weights', 'sample_mean_nll', 'weighted_sample_nll',
              'preclip_gradient_l2', 'clip_scale', 'actual_update_l2', 'update_vs_negative_gradient_cosine')
    report = {'status': 'complete_exploratory', 'operation': args.operation, 'left': 'ordinary', 'right': args.right,
              'same_initial_snapshot_sha256': a['initial_snapshot_sha256'], 'same_first_batch': True,
              'left_first_step': {k: a['first'][k] for k in fields}, 'right_first_step': {k: b['first'][k] for k in fields},
              'exact_gradient_cosine': cosine(a['grad'], b['grad']),
              'exact_actual_update_cosine': cosine(a['update'], b['update']),
              'left_result_sha256': a['result_sha256'], 'right_result_sha256': b['result_sha256'],
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'limitations': ['One shared first batch and a single seed cannot establish typical or downstream effects.',
                  'Loss weighting, gradient clipping and the optimizer jointly determine the first update.',
                  'Exact first-step gradient cosine is not the same as task correctness or generalization.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CLUSTER_FIRST_UPDATE_COMPLETE', json.dumps({k: report[k] for k in
          ('operation', 'right', 'same_first_batch', 'exact_gradient_cosine', 'exact_actual_update_cosine')}), flush=True)


if __name__ == '__main__':
    main()
