#!/usr/bin/env python3
"""Localize the exact anchors saved during ordinary SFT training.

This is a read-only analysis of the actual pre-clip batch gradients and AdamW
parameter updates. It never loads a model, runs inference or recomputes a
gradient. It cannot infer individual-example, token or span gradients from a
batch sum, and LoRA factor coordinates are not unconstrained base weights.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from collections import Counter
from itertools import combinations
from pathlib import Path
import re

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np


ROOT = Path.cwd()
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
RUN = BASE / 'ordinary'
OUT = BASE / 'online_sft_gradient_locations_v0_1'
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
MODEL_CONFIG = ROOT / 'models/base/qwen3_1_7b/config.json'
OPS = ('produce', 'judge', 'choose', 'change')
NAME_RE = re.compile(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sq(a: np.ndarray) -> float:
    x = a.astype(np.float64, copy=False).reshape(-1)
    return float(np.dot(x, x))


def cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    x = a.astype(np.float64, copy=False).reshape(-1)
    y = b.astype(np.float64, copy=False).reshape(-1)
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.dot(x, y) / den) if den else None


def normalized_slices(spec: list[dict], total: int) -> list[dict]:
    result, offset = [], 0
    for c in spec:
        m = NAME_RE.search(c['name'])
        if not m:
            raise ValueError('unexpected parameter: ' + c['name'])
        shape, count = c['shape'], int(c['elements'])
        if len(shape) != 2 or math.prod(shape) != count:
            raise ValueError('parameter shape mismatch: ' + c['name'])
        result.append({'name': c['name'], 'shape': shape, 'count': count,
                       'start': offset, 'end': offset + count,
                       'layer': int(m.group(1)), 'module': m.group(2), 'factor': m.group(3)})
        offset += count
    if offset != total:
        raise ValueError('parameter coordinate lengths do not add up')
    return result


def summarize_anchor(op: str, step: int, grad: np.ndarray, update: np.ndarray,
                     coords: list[dict], head_dim: int) -> tuple[dict, list[dict], list[dict]]:
    total_g, total_u = sq(grad), sq(update)
    if not total_g > 0 or not total_u > 0:
        raise ValueError('zero gradient or update: ' + op)
    layer_g, layer_u = np.zeros(28), np.zeros(28)
    group_g, group_u, group_count = Counter(), Counter(), Counter()
    layer_records, head_records, rows = [], [], []
    for c in coords:
        layer, module, factor = c['layer'], c['module'], c['factor']
        gv = grad[c['start']:c['end']].reshape(c['shape'])
        uv = update[c['start']:c['end']].reshape(c['shape'])
        gs, us = sq(gv), sq(uv)
        layer_g[layer] += gs
        layer_u[layer] += us
        for key in (module, 'factor_' + factor, module + '_' + factor):
            group_g[key] += gs
            group_u[key] += us
            group_count[key] += c['count']
        if factor == 'B':
            if c['shape'][0] % head_dim:
                raise ValueError('B output coordinate does not divide head dimension')
            row_energy = np.square(gv.astype(np.float64)).sum(axis=1)
            for head, value in enumerate(row_energy.reshape(-1, head_dim).sum(axis=1)):
                head_records.append({'operation': op, 'step': step, 'layer': layer,
                    'module': module, 'head_index': head, 'coordinate_kind': 'lora_B_output_rows',
                    'gradient_sq_share': float(value / total_g)})
            # Output coordinates of Q/V projections, not established MLP neurons.
            ids = np.argpartition(row_energy, -min(5, len(row_energy)))[-min(5, len(row_energy)):]
            for index in ids:
                rows.append({'layer': layer, 'module': module, 'output_coordinate': int(index),
                    'head_index': int(index // head_dim), 'within_head_coordinate': int(index % head_dim),
                    'gradient_sq_share': float(row_energy[index] / total_g)})
    total_params = len(grad)
    for layer in range(28):
        layer_records.append({'operation': op, 'step': step, 'layer': layer,
                              'gradient_sq_share': float(layer_g[layer] / total_g),
                              'update_sq_share': float(layer_u[layer] / total_u)})
    top_g = sorted(layer_records, key=lambda x: x['gradient_sq_share'], reverse=True)
    top_u = sorted(layer_records, key=lambda x: x['update_sq_share'], reverse=True)
    top_heads = sorted(head_records, key=lambda x: x['gradient_sq_share'], reverse=True)
    top_rows = sorted(rows, key=lambda x: x['gradient_sq_share'], reverse=True)
    groups = {k: {'parameter_fraction': group_count[k] / total_params,
                   'gradient_sq_share': group_g[k] / total_g,
                   'update_sq_share': group_u[k] / total_u,
                   'gradient_rms_vs_global': math.sqrt((group_g[k] / group_count[k]) / (total_g / total_params))}
              for k in sorted(group_g)}
    topg_ids = {x['layer'] for x in top_g[:5]}
    topu_ids = {x['layer'] for x in top_u[:5]}
    summary = {'operation': op, 'step': step, 'gradient_l2': math.sqrt(total_g),
        'actual_update_l2': math.sqrt(total_u), 'negative_gradient_vs_actual_update_cosine': cosine(-grad, update),
        'groups': groups, 'top_gradient_layers': top_g[:5], 'top_update_layers': top_u[:5],
        'top5_gradient_update_layer_overlap': sorted(topg_ids & topu_ids),
        'top_gradient_head_blocks': top_heads[:8], 'top_gradient_output_rows': top_rows[:8]}
    return summary, layer_records, head_records


def main() -> None:
    if OUT.exists():
        raise FileExistsError('preserving existing output: ' + str(OUT))
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    model = json.loads(MODEL_CONFIG.read_text(encoding='utf8'))
    if int(model['num_hidden_layers']) != 28 or int(model['head_dim']) != 128:
        raise ValueError('unexpected model geometry')
    provenance, all_anchors, all_layers, all_heads = {}, [], [], []
    gradients, coordinates, pair_by_op, log_by_op = {}, None, {}, {}
    for op in OPS:
        d = RUN / op
        result_path, coord_path = d / 'result.json', d / 'parameter_coordinates.json'
        anchor_path, log_path = d / 'exact_telemetry_anchors.npz', d / 'train_log.jsonl'
        result = json.loads(result_path.read_text(encoding='utf8'))
        if result['status'] != 'complete' or result['optimizer_steps'] != 626:
            raise ValueError('training did not complete: ' + op)
        spec = json.loads(coord_path.read_text(encoding='utf8'))
        if coordinates is None:
            coordinates = spec
        elif spec != coordinates:
            raise ValueError('trainable coordinate layout differs across functions')
        coords = normalized_slices(spec, result['trainable_parameters'])
        if any(c['layer'] not in range(28) for c in coords):
            raise ValueError('unexpected layer')
        with np.load(anchor_path, allow_pickle=False) as a:
            steps = a['steps'].tolist()
            gs = np.array(a['preclip_gradient'], dtype=np.float32)
            us = np.array(a['actual_update'], dtype=np.float32)
        if steps != [1, 313, 626] or gs.shape != us.shape or gs.shape != (3, result['trainable_parameters']):
            raise ValueError('unexpected exact anchors: ' + op)
        if not np.isfinite(gs).all() or not np.isfinite(us).all():
            raise ValueError('nonfinite anchors: ' + op)
        logs = {}
        with log_path.open(encoding='utf8') as f:
            for line in f:
                record = json.loads(line)
                if record['step'] in steps:
                    logs[record['step']] = record
        if set(logs) != set(steps):
            raise ValueError('training log missing anchor steps: ' + op)
        row_map = {}
        with gzip.open(BASE / 'data' / ('train_' + op + '.jsonl.gz'), 'rt', encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                row_map[row['sample_id']] = row['pair_id']
        pair_by_op[op], log_by_op[op] = {}, logs
        for i, step in enumerate(steps):
            anchor, layer_records, head_records = summarize_anchor(op, step, gs[i], us[i], coords, int(model['head_dim']))
            rec = logs[step]
            reported = rec.get('flat_preclip_gradient_l2', rec['preclip_gradient_l2'])
            if not math.isclose(anchor['gradient_l2'], reported, rel_tol=1e-4, abs_tol=1e-6):
                raise ValueError('saved anchor does not match real training log: ' + op + '/' + str(step))
            if not math.isclose(anchor['actual_update_l2'], rec['actual_update_l2'], rel_tol=1e-4, abs_tol=1e-6):
                raise ValueError('saved update does not match training log: ' + op + '/' + str(step))
            anchor['train_batch_samples'] = len(rec['sample_ids'])
            anchor['clip_scale'] = rec['clip_scale']
            pair_by_op[op][step] = {row_map[sample] for sample in rec['sample_ids']}
            gradients[(op, step)] = gs[i]
            all_anchors.append(anchor)
            all_layers.extend(layer_records)
            all_heads.extend(head_records)
        initial_adapter = d / 'checkpoints/step_0000/adapter/adapter_model.safetensors'
        provenance[op] = {'result_sha256': sha(result_path), 'anchors_sha256': sha(anchor_path),
                          'coordinates_sha256': sha(coord_path), 'log_sha256': sha(log_path),
                          'initial_adapter_sha256': sha(initial_adapter),
                          'data_sha256': result['data_sha256'], 'sample_count': result['train_samples'],
                          'optimizer_steps': result['optimizer_steps']}
    same_initial = len({x['initial_adapter_sha256'] for x in provenance.values()}) == 1
    cross_initial = []
    for left, right in combinations(OPS, 2):
        x, y = gradients[(left, 1)], gradients[(right, 1)]
        layer_cosines = []
        for layer in range(28):
            blocks = [c for c in coords if c['layer'] == layer]
            xa = np.concatenate([x[c['start']:c['end']] for c in blocks])
            ya = np.concatenate([y[c['start']:c['end']] for c in blocks])
            layer_cosines.append(cosine(xa, ya))
        cross_initial.append({'left': left, 'right': right, 'step': 1,
            'global_cosine': cosine(x, y), 'layer_cosines': layer_cosines,
            'shared_material_groups_in_batch': len(pair_by_op[left][1] & pair_by_op[right][1]),
            'left_groups_in_batch': len(pair_by_op[left][1]),
            'right_groups_in_batch': len(pair_by_op[right][1])})
    stable = {}
    for op in OPS:
        subset = [a for a in all_anchors if a['operation'] == op]
        counts = Counter(r['layer'] for a in subset for r in a['top_gradient_layers'])
        scores = []
        for layer in range(28):
            rs = [r for r in all_layers if r['operation'] == op and r['layer'] == layer]
            scores.append({'layer': layer, 'top5_anchor_count': counts[layer],
                           'mean_gradient_sq_share_over_3_anchors': sum(r['gradient_sq_share'] for r in rs) / 3})
        stable[op] = sorted(scores, key=lambda x: (x['top5_anchor_count'],
                            x['mean_gradient_sq_share_over_3_anchors']), reverse=True)[:8]
    report = {'status': 'complete_exploratory', 'source': 'actual in-training pre-clip batch gradients and AdamW parameter deltas',
        'base_model': 'Qwen3-1.7B', 'trainable_modules': cfg['target_modules'],
        'lora_rank': cfg['lora_r'], 'trainable_parameters': len(gradients[('produce', 1)]),
        'steps': [1, 313, 626], 'anchor_count': len(all_anchors), 'initial_adapter_sha256_matches': same_initial,
        'model_geometry': {k: model.get(k) for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                           'num_attention_heads', 'num_key_value_heads', 'head_dim')},
        'provenance': provenance, 'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
        'anchors': all_anchors, 'top5_layer_recurrence_across_three_anchors': stable,
        'initial_cross_function_cosines': cross_initial,
        'limits': ['Each anchor is one real batch, not independent examples or a token/span gradient.',
          'Three anchor steps per operation do not localize the full 626-step training trajectory.',
          'Only Q/V LoRA trainable factors are covered; frozen full weights and MLP are unobserved.',
          'LoRA B output rows group Q or KV projection dimensions, not established function neurons or attention scores.',
          'Different functions use different batches and separate training runs; later states differ.',
          'Top-energy coordinates are exploratory and can reflect format, content, length, loss scale or optimizer details.',
          'Reference data and task formulations are not fully independently reviewed.',
          'Exact vectors are used; no CountSketch is used for layer or coordinate attribution.']}
    OUT.mkdir(parents=True)
    (OUT / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    with (OUT / 'layer_records.jsonl').open('x', encoding='utf8') as f:
        for record in all_layers:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    with (OUT / 'head_records.jsonl').open('x', encoding='utf8') as f:
        for record in all_heads:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    print('LOCATION_COMPLETE', json.dumps({'anchors': len(all_anchors), 'same_initial': same_initial,
          'output': str(OUT)}, ensure_ascii=False), flush=True)
    for a in all_anchors:
        print('LOCATION_ANCHOR', a['operation'], a['step'],
              'top_layers', [(r['layer'], round(r['gradient_sq_share'], 4)) for r in a['top_gradient_layers'][:3]],
              'Q_V_gradient_share', [round(a['groups'][m]['gradient_sq_share'], 4) for m in ('q_proj', 'v_proj')],
              'A_B_gradient_share', [round(a['groups']['factor_' + m]['gradient_sq_share'], 4) for m in ('A', 'B')],
              'top_gradient_update_overlap', a['top5_gradient_update_layer_overlap'], flush=True)
    for op in OPS:
        print('LAYER_RECURRENCE', op, [(v['layer'], v['top5_anchor_count'],
              round(v['mean_gradient_sq_share_over_3_anchors'], 4)) for v in stable[op][:5]], flush=True)
    for row in cross_initial:
        print('INITIAL_DIRECTION', row['left'], row['right'], 'cosine', round(row['global_cosine'], 4),
              'shared_materials', row['shared_material_groups_in_batch'], flush=True)


if __name__ == '__main__':
    main()
