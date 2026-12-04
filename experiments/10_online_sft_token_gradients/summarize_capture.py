#!/usr/bin/env python3
"""Summarize completed live-SFT capture and verify its recorded file inventory.

This checks metadata, shapes, file sizes and summary counts; it does not read
every gradient value or assert that training improved functional performance.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/online_sft_token_gradients_v0_1'


def moments(values):
    a = np.asarray(list(values), dtype=np.float64)
    return {'min': float(a.min()), 'median': float(np.median(a)), 'p90': float(np.quantile(a, .9)), 'max': float(a.max())}


def main():
    plan = json.loads((RUN / 'plan.json').read_text(encoding='utf8'))
    completed = json.loads((RUN / 'summary.json').read_text(encoding='utf8'))
    if completed['status'] != 'complete':
        raise ValueError('Training has not completed')
    records = []
    lengths = defaultdict(list)
    families, languages, operations = Counter(), Counter(), Counter()
    for path in sorted((RUN / 'sequences').glob('*/metadata.json')):
        meta = json.loads(path.read_text(encoding='utf8'))
        if meta.get('status') != 'complete_sequence':
            raise ValueError('Incomplete sequence: ' + str(path))
        file = path.parent / 'token_gradients.npy'
        if not file.is_file() or file.stat().st_size != meta['gradient_file_bytes']:
            raise ValueError('Missing gradient file or size mismatch: ' + str(file))
        arr = np.load(file, mmap_mode='r')
        if list(arr.shape) != meta['gradient_shape'] or arr.dtype != np.float32:
            raise ValueError('Gradient metadata does not match array: ' + str(file))
        del arr
        if not (path.parent / 'token_losses.npy').is_file():
            raise ValueError('Missing token losses: ' + str(path.parent))
        records.append(meta)
        operations[meta['operation']] += 1
        families[meta['task_family']] += 1
        languages[meta['language']] += 1
        lengths[meta['operation']].append(meta['target_tokens'])
    partials = list((RUN / 'sequences').glob('*/*.partial'))
    total_tokens = sum(m['target_tokens'] for m in records)
    if partials or len(records) != plan['total_sequences'] or total_tokens != plan['total_target_tokens']:
        raise ValueError('Incomplete capture or unexpected counts')
    if len({m['sample_id'] for m in records}) != len(records):
        raise ValueError('Duplicate sample records')
    log = [json.loads(line) for line in (RUN / 'train_log.jsonl').read_text(encoding='utf8').splitlines() if line]
    if len(log) != completed['steps'] or [r['step'] for r in log] != list(range(1, len(log) + 1)):
        raise ValueError('Missing or reordered optimizer updates')
    update_cos = []
    for record in log:
        path = RUN / 'updates' / f"step_{record['step']:04d}.npz"
        with np.load(path) as data:
            gradient = data['preclip_gradient'].astype(np.float64)
            actual = data['actual_update'].astype(np.float64)
        if gradient.shape != actual.shape:
            raise ValueError('Gradient and update shapes differ')
        denominator = float(np.linalg.norm(gradient) * np.linalg.norm(actual))
        update_cos.append({'step': record['step'],
                           'cosine_negative_batch_gradient_to_update': float(np.dot(-gradient, actual) / denominator) if denominator else None,
                           'preclip_gradient_l2': record['preclip_gradient_l2'], 'clip_scale': record['clip_scale'],
                           'actual_update_l2': record['actual_update_l2']})
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': completed['status'], 'steps': len(log), 'groups': completed['groups'],
        'sequence_count': len(records), 'target_token_count': total_tokens,
        'gradient_file_count': len(records), 'gradient_file_bytes': sum(m['gradient_file_bytes'] for m in records),
        'partial_files': len(partials), 'sample_counts_by_operation': dict(sorted(operations.items())),
        'sample_counts_by_family': dict(sorted(families.items())), 'sample_counts_by_language': dict(sorted(languages.items())),
        'target_length_by_operation': {k: moments(v) for k, v in sorted(lengths.items())},
        'token_to_sample_gradient_reconstruction_error': moments(m['gradient_reconstruction_relative_error'] for m in records),
        'token_to_sample_gradient_reconstruction_cosine': moments(m['gradient_reconstruction_cosine'] for m in records if m['gradient_reconstruction_cosine'] is not None),
        'clip_count': sum(r['clip_scale'] < .999999 for r in log),
        'clip_scale': moments(r['clip_scale'] for r in log),
        'actual_update_cosine_to_negative_preclip_gradient': moments(r['cosine_negative_batch_gradient_to_update'] for r in update_cos if r['cosine_negative_batch_gradient_to_update'] is not None),
        'optimizer_updates': update_cos,
        'elapsed_seconds': completed['elapsed_seconds'], 'peak_allocated_gib': completed['peak_allocated_gib'],
        'training_script_sha256': completed['script_sha256'], 'config_sha256': completed['config_sha256'],
        'plan_sha256': completed['plan_sha256'],
        'limitations': [
            'Inventory checks cover metadata, dtype, shapes and file sizes; they are not full-file checksums.',
            'Per-token gradients cover seven selected Q/V LoRA layers and reference answer tokens, not all base-model parameters.',
            'BF16 reconstruction errors are numerical comparisons, not functional quality metrics.',
            'Negative batch gradient and AdamW update are distinct from a token or span-specific update.',
            'Training-set references and natural-language process supervision are not fully independently reviewed.',
        ],
    }
    dest = RUN / 'analysis/capture_overview'
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / 'summary.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print('CAPTURE_SUMMARY', json.dumps({key: report[key] for key in (
        'status', 'steps', 'groups', 'sequence_count', 'target_token_count', 'gradient_file_bytes',
        'sample_counts_by_operation', 'token_to_sample_gradient_reconstruction_error',
        'token_to_sample_gradient_reconstruction_cosine', 'clip_count', 'elapsed_seconds', 'peak_allocated_gib')}, ensure_ascii=False), flush=True)
    print('CAPTURE_SUMMARY_FILE', str(path), hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
