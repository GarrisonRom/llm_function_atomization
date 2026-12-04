#!/usr/bin/env python3
"""Audit a completed ordinary SFT run and calibrate its gradient sketches."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--run-directory', type=Path, help='Optional explicit training run directory')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('invalid operation')
    dest = args.run_directory.resolve() if args.run_directory else ROOT / cfg['output_directory'] / args.operation
    output = dest / 'telemetry_audit.json'
    if output.exists():
        raise FileExistsError(output)
    result = json.loads((dest / 'result.json').read_text(encoding='utf8'))
    if result['status'] != 'complete' or result['config_sha256'] != sha(CONFIG):
        raise ValueError('run incomplete or configuration changed')
    with (dest / 'train_log.jsonl').open(encoding='utf8') as stream:
        logs = [json.loads(line) for line in stream]
    if len(logs) != result['optimizer_steps'] or [row['step'] for row in logs] != list(range(1, len(logs) + 1)):
        raise ValueError('training log is incomplete')
    order_hash = hashlib.sha256()
    for row in logs:
        if len(row['sample_ids']) != row['examples_in_step'] or row['preclip_gradient_l2'] < 0:
            raise ValueError('invalid batch record')
        for sample in row['sample_ids']:
            order_hash.update((sample + '\n').encode('utf8'))
        scale = min(1.0, cfg['clip_threshold'] / (row['preclip_gradient_l2'] + 1e-6))
        if not np.isclose(scale, row['clip_scale'], atol=1e-8, rtol=1e-7):
            raise ValueError('clipping scale mismatch')
    if order_hash.hexdigest() != result['training_order_sha256']:
        raise ValueError('training order hash mismatch')
    steps, gradients, updates = [], [], []
    for path in sorted((dest / 'sketches').glob('*.npz')):
        with np.load(path, allow_pickle=False) as ar:
            steps.extend(ar['steps'].tolist())
            gradients.extend(ar['preclip_gradient'])
            updates.extend(ar['actual_update'])
    if steps != list(range(1, len(logs) + 1)):
        raise ValueError('sketch steps are incomplete')
    gradients, updates = np.stack(gradients), np.stack(updates)
    if gradients.shape != (len(logs), cfg['gradient_sketch_dimensions']) or updates.shape != gradients.shape:
        raise ValueError('sketch shape mismatch')
    if not np.isfinite(gradients).all() or not np.isfinite(updates).all():
        raise ValueError('non-finite sketches')
    with np.load(dest / 'exact_telemetry_anchors.npz', allow_pickle=False) as ar:
        anchor_steps = ar['steps'].tolist()
        exact_grad, exact_update = ar['preclip_gradient'], ar['actual_update']
    if anchor_steps != result['exact_anchor_steps']:
        raise ValueError('anchor steps mismatch')
    exact, projected, anchor_checks = [], [], []
    for i, step in enumerate(anchor_steps):
        g, d = exact_grad[i], exact_update[i]
        record = logs[step - 1]
        norm, delta_norm = float(np.linalg.norm(g)), float(np.linalg.norm(d))
        cos = cosine(g, -d)
        # The clipping implementation reduces per-tensor norms; the saved
        # exact vector uses a flat reduction. These differ slightly on GPU.
        if not np.isclose(norm, record['preclip_gradient_l2'], rtol=1e-4, atol=1e-7):
            raise ValueError('exact anchor gradient norm mismatch')
        if not np.isclose(delta_norm, record['actual_update_l2'], rtol=2e-5, atol=1e-7):
            raise ValueError('exact anchor update norm mismatch')
        if cos is not None and not np.isclose(cos, record['update_vs_negative_preclip_gradient_cosine'], rtol=2e-5, atol=1e-7):
            raise ValueError('exact anchor update cosine mismatch')
        exact.extend([g, d]); projected.extend([gradients[step-1], updates[step-1]])
        anchor_checks.append({'step': step, 'preclip_gradient_l2': norm, 'actual_update_l2': delta_norm,
                              'update_vs_negative_gradient_cosine': cos})
    errors = []
    for i, j in itertools.combinations(range(len(exact)), 2):
        true, approx = cosine(exact[i], exact[j]), cosine(projected[i], projected[j])
        if true is not None and approx is not None:
            errors.append(abs(true - approx))
    p95 = float(np.quantile(errors, .95)) if errors else None
    audit = {'status': 'passed_scalar_and_completeness_checks', 'operation': args.operation,
             'steps': len(logs), 'examples_seen': sum(r['examples_in_step'] for r in logs),
             'clipped_steps': sum(r['preclip_gradient_l2'] > cfg['clip_threshold'] for r in logs),
             'sample_mean_nll_first': logs[0]['sample_mean_nll'],
             'sample_mean_nll_last': logs[-1]['sample_mean_nll'], 'anchor_checks': anchor_checks,
             'sketch_calibration': {'anchor_vectors': len(exact), 'nonzero_pairs': len(errors),
                 'absolute_cosine_error_p95': p95,
                 'status': 'p95_error_at_most_0.05' if p95 is not None and p95 <= .05 else 'failed_or_unavailable'},
             'result_sha256': sha(dest / 'result.json'), 'log_sha256': sha(dest / 'train_log.jsonl'),
             'audit_script_sha256': sha(Path(__file__)),
             'limitations': ['Only six exact vectors from this training trajectory are calibration anchors.',
                 'Sketch calibration is not a guarantee for every step.',
                 'These measurements do not establish task accuracy or generalization.']}
    if audit['clipped_steps'] != result['clipped_steps'] or audit['examples_seen'] != result['examples_seen']:
        raise ValueError('run aggregate count mismatch')
    with output.open('x', encoding='utf8') as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('TRAIN_TELEMETRY_AUDITED', json.dumps({'operation': args.operation, 'steps': len(logs),
          'sketch_calibration': audit['sketch_calibration']}), flush=True)


if __name__ == '__main__':
    main()
