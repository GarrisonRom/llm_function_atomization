#!/usr/bin/env python3
"""Summarize recorded real SFT gradients and AdamW updates descriptively."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def describe(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('nonfinite telemetry value')
    if not len(arr):
        return {'n': 0, 'mean': None, 'median': None, 'p05': None, 'p95': None}
    return {'n': len(arr), 'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p05': float(np.quantile(arr, .05)), 'p95': float(np.quantile(arr, .95))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    status = BASE / 'ordinary/queue/status.json'
    if not status.exists() or json.loads(status.read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('ordinary training queue incomplete')
    dest = BASE / 'training_telemetry_analysis_v1_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError('existing telemetry analysis retained')
    outputs = []
    for op in OPS:
        folder = BASE / 'ordinary' / op
        result_path, audit_path, log_path = folder / 'result.json', folder / 'telemetry_audit.json', folder / 'train_log.jsonl'
        result = json.loads(result_path.read_text(encoding='utf8'))
        audit = json.loads(audit_path.read_text(encoding='utf8'))
        if (result.get('status') != 'complete' or audit.get('status') != 'passed_scalar_and_completeness_checks'
                or audit.get('result_sha256') != sha(result_path) or audit.get('log_sha256') != sha(log_path)):
            raise ValueError('training or telemetry audit mismatch: ' + op)
        with log_path.open(encoding='utf8') as stream:
            logs = [json.loads(line) for line in stream]
        if len(logs) != result['optimizer_steps'] or len(logs) != 626:
            raise ValueError('unexpected telemetry steps: ' + op)
        periods = (('first_64_updates', logs[:64]), ('last_64_updates', logs[-64:]), ('all_updates', logs))
        fields = ('sample_mean_nll', 'preclip_gradient_l2', 'clip_scale', 'actual_update_l2',
                  'update_vs_negative_preclip_gradient_cosine')
        windows = []
        for name, subset in periods:
            summary = {field: describe([row.get(field) for row in subset]) for field in fields}
            summary.update({'period': name, 'steps': len(subset),
                            'examples_seen': sum(row['examples_in_step'] for row in subset),
                            'clipped_steps': sum(row['preclip_gradient_l2'] > cfg['clip_threshold'] for row in subset),
                            'negative_update_cosine_steps': sum(row.get('update_vs_negative_preclip_gradient_cosine') is not None
                                                                and row['update_vs_negative_preclip_gradient_cosine'] < 0 for row in subset)})
            windows.append(summary)
        outputs.append({'operation': op, 'train_samples': result['train_samples'],
                        'examples_seen': result['examples_seen'], 'optimizer_steps': result['optimizer_steps'],
                        'target_tokens_seen': result['target_tokens_seen'], 'train_seconds': result['train_seconds'],
                        'clipped_steps': result['clipped_steps'], 'peak_allocated_gib': result['peak_allocated_gib_training'],
                        'sketch_calibration': audit['sketch_calibration'], 'periods': windows,
                        'result_sha256': sha(result_path), 'audit_sha256': sha(audit_path), 'log_sha256': sha(log_path)})
    partial.mkdir(parents=True)
    report = {'status': 'complete_descriptive_not_causal', 'operations': outputs, 'script_sha256': sha(Path(__file__)),
              'config_sha256': sha(CONFIG),
              'limitations': ['Training loss summarizes different sampled batches at changing parameter states.',
                  'AdamW momentum, adaptive scaling, clipping and weight decay can all affect update direction.',
                  'Different functions use distinct adapters, data, target lengths and task mixtures.',
                  'Low loss or cosine does not measure answer correctness or establish a mechanism.',
                  'Each sketch calibration uses only six exact vectors.',
                  'Single seed; candidate targets and roles have not been fully human reviewed.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('MATCHED_TELEMETRY_ANALYSIS_COMPLETE', json.dumps({'operations': len(outputs)}), flush=True)


if __name__ == '__main__':
    main()
