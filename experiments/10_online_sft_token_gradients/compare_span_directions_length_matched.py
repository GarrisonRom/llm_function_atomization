#!/usr/bin/env python3
"""Compare cross-material span directions with shuffled output-length controls.

This reads the saved live-SFT gradients and held-out analysis materials. It
does not run a model or modify training. Each sample's controls keep its
number of segments and exact multiset of output-token lengths.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from discover_gradient_spans import task_rng


ROOT = Path.cwd()
cfg = json.loads((ROOT / 'configs/training/gradient_span_discovery_v0_1.json').read_text(encoding='utf8'))
source = ROOT / cfg['source_capture']
base = ROOT / cfg['output_directory']


def write_json(path, obj):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
    os.replace(tmp, path)


def sums(values, lengths):
    endpoints = np.cumsum(lengths).astype(int)
    starts = np.concatenate(([0], endpoints[:-1]))
    return torch.stack([torch.sum(values[int(a):int(b)], dim=0, dtype=torch.float64).float()
                        for a, b in zip(starts, endpoints)])


def normalized(v):
    norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    if bool((norms <= 1e-12).any()):
        return None
    return v / norms


def scores_for_controls(left, right):
    # [control, span, parameter] -> scores for all pairs of control partitions.
    na, ka, dim = left.shape
    nb, kb, dim2 = right.shape
    if dim != dim2:
        raise ValueError('Gradient coordinates differ')
    matrix = (left.reshape(na * ka, dim) @ right.reshape(nb * kb, dim).T)
    matrix = matrix.reshape(na, ka, nb, kb).permute(0, 2, 1, 3)
    return (matrix.max(dim=3).values.mean(dim=2) + matrix.max(dim=2).values.mean(dim=2)) / 2


def summary(rows):
    by_step = defaultdict(list)
    for row in rows:
        by_step[row['step']].append(row['candidate_minus_length_matched_control'])
    values = [float(np.mean(v)) for v in by_step.values()]
    return {'pairs': len(rows), 'steps': len(values),
            'step_equal_weighted_gain_mean': float(np.mean(values)) if values else None,
            'step_equal_weighted_gain_median': float(np.median(values)) if values else None,
            'step_gain_min': float(np.min(values)) if values else None,
            'step_gain_max': float(np.max(values)) if values else None,
            'positive_steps': sum(x > 0 for x in values),
            'pair_weighted_candidate_mean': float(np.mean([r['candidate_match'] for r in rows])) if rows else None,
            'pair_weighted_control_mean': float(np.mean([r['length_matched_control_mean'] for r in rows])) if rows else None}


def main():
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .45:
        raise RuntimeError('CUDA unavailable or GPU fraction exceeds authorization')
    if torch.cuda.mem_get_info()[0] < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('Insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in (base / 'segmentation/samples.jsonl').read_text(encoding='utf8').splitlines()]
    eligible = [r for r in rows if r['split'] == 'heldout' and r['status'] == 'eligible' and r.get('segments', 0) >= 2]
    out = base / 'span_length_matched_directions'
    if out.exists():
        raise FileExistsError('Refusing to overwrite output')
    out.mkdir()
    started = time.monotonic()
    state = {'status': 'running', 'eligible_samples': len(eligible), 'completed_heldout_steps': 0}
    write_json(base / 'length_matched_directions_status.json', state)
    try:
        pairs, sample_notes = [], []
        steps = sorted({row['step'] for row in rows if row['split'] == 'heldout'})
        for step in steps:
            available = []
            for row in [r for r in eligible if r['step'] == step]:
                lengths = np.asarray([s['token_length'] for s in row['spans']], dtype=int)
                if len(set(map(int, lengths))) == 1:
                    sample_notes.append({'sample_id': row['sample_id'], 'status': 'identical_lengths_no_nontrivial_permutation'})
                    continue
                path = source / 'sequences' / f"step_{step:04d}_seq_{row['sequence_in_batch']:02d}"
                values = np.load(path / 'token_gradients.npy', mmap_mode='r')
                raw_cpu = np.array(values[:row['total_tokens']], copy=True)
                raw_gpu = torch.from_numpy(raw_cpu).to('cuda')
                candidate_path = base / 'span_directions/gradients' / f"step_{step:04d}_seq_{row['sequence_in_batch']:02d}.npz"
                with np.load(candidate_path) as archive:
                    candidate = torch.from_numpy(archive['candidate_sum']).to('cuda')
                candidate = normalized(candidate)
                if candidate is None:
                    sample_notes.append({'sample_id': row['sample_id'], 'status': 'near_zero_candidate_gradient'})
                    continue
                rng = task_rng(cfg['random_seed'], row['sample_id'], 'length_matched_direction_control')
                seen, controls = set(), []
                for _ in range(128):
                    shuffled = rng.permutation(lengths)
                    if np.array_equal(shuffled, lengths):
                        continue
                    key = tuple(int(x) for x in shuffled)
                    if key in seen:
                        continue
                    seen.add(key)
                    v = normalized(sums(raw_gpu, shuffled))
                    if v is not None:
                        controls.append(v)
                    if len(controls) >= 8:
                        break
                if not controls:
                    sample_notes.append({'sample_id': row['sample_id'], 'status': 'no_nonzero_length_matched_control'})
                    continue
                available.append((row, candidate.unsqueeze(0), torch.stack(controls)))
                sample_notes.append({'sample_id': row['sample_id'], 'status': 'eligible', 'distinct_controls': len(controls)})
                del values, raw_cpu, raw_gpu
            for i in range(len(available)):
                a, ca, ra = available[i]
                for j in range(i + 1, len(available)):
                    b, cb, rb = available[j]
                    if a['pair_id'] == b['pair_id']:
                        relation = 'same_material_different_function'
                    elif a['operation'] == b['operation']:
                        relation = 'different_material_same_function'
                    else:
                        relation = 'different_material_different_function'
                    observed = float(scores_for_controls(ca, cb).item())
                    controls = scores_for_controls(ra, rb)
                    control_mean = float(controls.mean())
                    pairs.append({'step': step, 'relation': relation,
                        'operation_a': a['operation'], 'operation_b': b['operation'],
                        'family_a': a['task_family'], 'family_b': b['task_family'],
                        'sample_id_a': a['sample_id'], 'sample_id_b': b['sample_id'],
                        'candidate_match': observed, 'length_matched_control_mean': control_mean,
                        'candidate_minus_length_matched_control': observed - control_mean,
                        'control_combinations': int(controls.numel())})
            state.update({'completed_heldout_steps': state['completed_heldout_steps'] + 1,
                          'pair_count': len(pairs), 'elapsed_seconds': round(time.monotonic() - started, 1),
                          'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3)})
            if state['completed_heldout_steps'] % 5 == 0:
                write_json(base / 'length_matched_directions_status.json', state)
                print('LENGTH_DIRECTION_PROGRESS', json.dumps(state, ensure_ascii=False), flush=True)
            del available
        with (out / 'pair_records.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in pairs:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        with (out / 'sample_controls.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in sample_notes:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        report = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                  'heldout_steps': len(steps), 'eligible_segmented_samples': len(eligible),
                  'samples_with_controls': sum(r['status'] == 'eligible' for r in sample_notes),
                  'samples_without_controls': sum(r['status'] != 'eligible' for r in sample_notes),
                  'summary_by_relation': {relation: summary([p for p in pairs if p['relation'] == relation])
                      for relation in ('same_material_different_function', 'different_material_same_function',
                                       'different_material_different_function')},
                  'elapsed_seconds': round(time.monotonic() - started, 1),
                  'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'limitations': [
                      'Length-shuffled controls preserve each sample’s number and multiset of output-token lengths, not its original boundaries.',
                      'Pairs are compared within the same training step, with a different dropout draw per sample.',
                      'Material-holdout groups still appeared in the original SFT trajectory; samples with no viable controls are excluded.',
                      'The best matching of multiple spans is optimistic, even though each sample’s control has the same span count.',
                      'These are saved SFT-gradient similarities, not an evaluation of causal structure or functional performance.',
                  ]}
        write_json(out / 'summary.json', report)
        state.update({'status': 'complete', 'elapsed_seconds': report['elapsed_seconds']})
        write_json(base / 'length_matched_directions_status.json', state)
        print('LENGTH_DIRECTION_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update({'status': 'failed', 'exception_type': type(exc).__name__, 'message': str(exc),
                      'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - started, 1)})
        write_json(base / 'length_matched_directions_status.json', state)
        raise


if __name__ == '__main__':
    main()
