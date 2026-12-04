#!/usr/bin/env python3
"""Save real span-gradient sums and compare matched examples within each SFT step.

Inputs are previously captured SFT token gradients and unsupervised boundaries.
No model forward pass, generated data or gradient reweighting is involved.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
import torch


ROOT = Path.cwd()
cfg = json.loads((ROOT / 'configs/training/gradient_span_discovery_v0_1.json').read_text(encoding='utf8'))
source = ROOT / cfg['source_capture']
base = ROOT / cfg['output_directory']


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
    os.replace(tmp, path)


def span_sums(g, spans):
    return torch.stack([torch.sum(g[s['token_start_inclusive']:s['token_end_exclusive']],
                                  dim=0, dtype=torch.float64).float() for s in spans])


def span_locations(vectors, coords, q20):
    result = []
    layer_map = defaultdict(list)
    for c in coords:
        layer_map[c['layer']].append(c)
    for vector in vectors:
        total = float(torch.dot(vector.double(), vector.double()))
        layers = {}
        for layer, blocks in layer_map.items():
            energy = 0.0
            for c in blocks:
                part = vector[c['start']:c['end']].double()
                energy += float(torch.dot(part, part))
            layers[str(layer)] = energy / total if total else None
        matrix = vector[q20['start']:q20['end']].reshape(q20['shape']).double()
        row_energy = torch.sum(matrix * matrix, dim=1)
        values, indices = torch.topk(row_energy, 3)
        result.append({'gradient_l2': total ** .5,
                       'layer_squared_norm_shares': layers,
                       'layer20_q_lora_B_top3_rows': [{'row': int(i), 'share_of_seven_layer_squared_norm': float(v) / total if total else None}
                                                     for v, i in zip(values, indices)]})
    return result


def match_score(left, right):
    nl, nr = torch.linalg.vector_norm(left, dim=1), torch.linalg.vector_norm(right, dim=1)
    if bool((nl <= 1e-12).any()) or bool((nr <= 1e-12).any()):
        return None
    matrix = (left / nl[:, None]) @ (right / nr[:, None]).T
    value = (matrix.max(dim=1).values.mean() + matrix.max(dim=0).values.mean()) / 2
    return float(value)


def summarize_pairs(pairs):
    by_step = defaultdict(list)
    for row in pairs:
        by_step[row['step']].append(row['candidate_minus_random_match'])
    steps = [float(np.mean(values)) for values in by_step.values()]
    return {'pair_count': len(pairs), 'distinct_training_steps': len(steps),
            'candidate_match_mean': float(np.mean([p['candidate_match'] for p in pairs])) if pairs else None,
            'random_match_mean': float(np.mean([p['random_match'] for p in pairs])) if pairs else None,
            'step_equal_weighted_gain_mean': float(np.mean(steps)) if steps else None,
            'step_equal_weighted_gain_median': float(np.median(steps)) if steps else None,
            'steps_positive': sum(v > 0 for v in steps)}


def main():
    if json.loads((base / 'segmentation_status.json').read_text(encoding='utf8'))['status'] != 'complete':
        raise ValueError('Span segmentation is incomplete')
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .45:
        raise RuntimeError('CUDA unavailable or allocation exceeds authorized fraction')
    if torch.cuda.mem_get_info()[0] < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('Insufficient free GPU memory')
    if shutil.disk_usage(base).free < cfg['disk_min_remaining_gib'] * 1024**3:
        raise RuntimeError('Insufficient disk reserve')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    raw_coords = json.loads((source / 'parameter_coordinates.json').read_text(encoding='utf8'))['coordinates']
    coords = []
    for coord in raw_coords:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.', coord['name'])
        if not match:
            raise ValueError('Unrecognized LoRA coordinate')
        coords.append({**coord, 'layer': int(match.group(1))})
    q20 = next(c for c in coords if '.layers.20.self_attn.q_proj.lora_B.' in c['name'])
    rows = [json.loads(line) for line in (base / 'segmentation/samples.jsonl').read_text(encoding='utf8').splitlines()]
    if len(rows) != 400:
        raise ValueError('Unexpected segmentation inventory')
    out = base / 'span_directions'
    if out.exists():
        raise FileExistsError('Refusing to overwrite span direction output')
    out.mkdir()
    (out / 'gradients').mkdir()
    started = time.monotonic()
    state = {'status': 'running', 'completed_steps': 0, 'total_steps': 50}
    write_json(base / 'directions_status.json', state)
    try:
        pair_records, sample_count, span_count, bytes_written = [], 0, 0, 0
        with (out / 'samples.jsonl').open('x', encoding='utf8', newline='\n') as sample_out:
            for step in range(1, 51):
                batch = [r for r in rows if r['step'] == step]
                if len(batch) != 8 or len({r['split'] for r in batch}) != 1:
                    raise ValueError('Invalid training-step grouping')
                vectors = []
                for row in batch:
                    if row['status'] != 'eligible' or row.get('segments', 0) < 2:
                        continue
                    path = source / 'sequences' / f"step_{step:04d}_seq_{row['sequence_in_batch']:02d}"
                    meta = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
                    values = np.load(path / 'token_gradients.npy', mmap_mode='r')
                    if list(values.shape) != meta['gradient_shape'] or meta['sample_id'] != row['sample_id']:
                        raise ValueError('Source gradient mismatch')
                    raw_cpu = np.array(values[:row['total_tokens']], copy=True)
                    raw_gpu = torch.from_numpy(raw_cpu).to('cuda')
                    candidate = span_sums(raw_gpu, row['spans'])
                    random = span_sums(raw_gpu, row['random_control_spans'])
                    if candidate.shape != random.shape:
                        raise ValueError('Random control does not match span count')
                    candidate_cpu, random_cpu = candidate.cpu().numpy(), random.cpu().numpy()
                    dest = out / 'gradients' / f"step_{step:04d}_seq_{row['sequence_in_batch']:02d}.npz"
                    tmp = dest.with_name(dest.name + '.partial')
                    with tmp.open('wb') as stream:
                        np.savez(stream, candidate_sum=candidate_cpu, random_sum=random_cpu)
                    os.replace(tmp, dest)
                    locations = span_locations(candidate, coords, q20)
                    record = {key: row[key] for key in ('step', 'sequence_in_batch', 'sample_id', 'pair_id',
                              'split', 'operation', 'task_family', 'language', 'segments', 'total_tokens')}
                    record.update({'span_gradient_file': dest.name, 'span_gradient_file_bytes': dest.stat().st_size,
                        'raw_gradient_definition': 'sum of recorded unscaled token-loss gradients in nominal span, excluding terminal EOS',
                        'training_batch_contribution_scale': meta['batch_contribution_scale'],
                        'candidate_spans': [{**s, **location} for s, location in zip(row['spans'], locations)],
                        'random_control_spans': row['random_control_spans']})
                    sample_out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                    sample_count += 1
                    span_count += len(row['spans'])
                    bytes_written += dest.stat().st_size
                    vectors.append((row, candidate, random))
                    del values, raw_cpu, raw_gpu, candidate_cpu, random_cpu
                for i in range(len(vectors)):
                    a, ca, ra = vectors[i]
                    for j in range(i + 1, len(vectors)):
                        b, cb, rb = vectors[j]
                        if a['pair_id'] == b['pair_id']:
                            relation = 'same_material_different_function'
                        elif a['operation'] == b['operation']:
                            relation = 'different_material_same_function'
                        else:
                            relation = 'different_material_different_function'
                        candidate, random = match_score(ca, cb), match_score(ra, rb)
                        if candidate is None or random is None:
                            continue
                        pair_records.append({'step': step, 'split': a['split'], 'relation': relation,
                            'sample_id_a': a['sample_id'], 'sample_id_b': b['sample_id'],
                            'pair_id_a': a['pair_id'], 'pair_id_b': b['pair_id'],
                            'operation_a': a['operation'], 'operation_b': b['operation'],
                            'family_a': a['task_family'], 'family_b': b['task_family'],
                            'span_count_a': a['segments'], 'span_count_b': b['segments'],
                            'candidate_match': candidate, 'random_match': random,
                            'candidate_minus_random_match': candidate - random})
                sample_out.flush()
                state.update({'completed_steps': step, 'saved_sequences': sample_count,
                              'saved_candidate_spans': span_count, 'gradient_file_bytes': bytes_written,
                              'elapsed_seconds': round(time.monotonic() - started, 1),
                              'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                              'updated_utc': datetime.now(timezone.utc).isoformat()})
                if step % 5 == 0:
                    write_json(base / 'directions_status.json', state)
                    print('DIRECTIONS_PROGRESS', json.dumps(state, ensure_ascii=False), flush=True)
                del vectors
        with (out / 'pair_records.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in pair_records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        report = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                  'saved_sequences': sample_count, 'saved_candidate_spans': span_count,
                  'gradient_file_bytes': bytes_written, 'pair_count': len(pair_records),
                  'summary_by_split_and_relation': {split + '/' + relation: summarize_pairs(
                      [p for p in pair_records if p['split'] == split and p['relation'] == relation])
                      for split in ('discovery', 'heldout') for relation in (
                          'same_material_different_function', 'different_material_same_function', 'different_material_different_function')},
                  'elapsed_seconds': round(time.monotonic() - started, 1),
                  'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'limitations': [
                      'Best-match cosine is optimistic when many spans are present; the random control matches span count in each sample.',
                      'Only samples with at least two discovered spans are compared; missingness and selection may bias results.',
                      'Same-step samples share model parameters but differ in prompt, target, dropout and potentially task family.',
                      'Step comparisons remain part of a single SFT trajectory with templated training data; held-out groups were used for SFT.',
                      'A layer share or LoRA matrix row is a parameter coordinate, not a causal neuron or cognitive stage.',
                      'Span sums exclude EOS, use nominal boundaries inside uncertain gaps, and are not isolated AdamW updates.',
                  ]}
        write_json(out / 'summary.json', report)
        state.update({'status': 'complete', 'elapsed_seconds': report['elapsed_seconds'],
                      'updated_utc': datetime.now(timezone.utc).isoformat()})
        write_json(base / 'directions_status.json', state)
        print('DIRECTIONS_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update({'status': 'failed', 'exception_type': type(exc).__name__, 'message': str(exc),
                      'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - started, 1)})
        write_json(base / 'directions_status.json', state)
        raise


if __name__ == '__main__':
    main()
