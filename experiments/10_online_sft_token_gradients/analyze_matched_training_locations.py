#!/usr/bin/env python3
"""Locate the recorded mean SFT signal for matched tasks at the same batch state.

Only completed training samples are used. Token gradients are averaged with
the original per-sample mean-loss contract; finite-precision reconstruction is
approximate. Parameter rows are LoRA projection coordinates, not neurons.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path.cwd()
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/online_sft_token_gradients_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')


def cosine(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den else None


def mean_gradient(path, meta):
    a = np.load(path / 'token_gradients.npy', mmap_mode='r')
    if list(a.shape) != meta['gradient_shape'] or len(a) != meta['target_tokens']:
        raise ValueError('Incomplete or inconsistent gradients: ' + str(path))
    result = np.zeros(a.shape[1], dtype=np.float64)
    for start in range(0, len(a), 8):
        result += np.sum(a[start:start + 8], axis=0, dtype=np.float64)
    return result / len(a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-step', type=int, default=10, help='Analyze fully completed steps up to this number; 0 means all.')
    p.add_argument('--label', default='matched_first_ten_steps')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.label):
        raise ValueError('Invalid label')
    dest = RUN / 'analysis' / args.label
    dest.mkdir(parents=True, exist_ok=False)
    coords = json.loads((RUN / 'parameter_coordinates.json').read_text(encoding='utf8'))['coordinates']
    selected = {}
    for coord in coords:
        for layer in (11, 20):
            for module in ('q_proj', 'v_proj'):
                fragment = f'.layers.{layer}.self_attn.{module}.lora_B.'
                if fragment in coord['name']:
                    selected[f'layer_{layer}/{module}/lora_B'] = coord
    if len(selected) != 4:
        raise ValueError('Expected four selected coordinates')
    by_step = defaultdict(list)
    for path in sorted((RUN / 'sequences').glob('*/metadata.json')):
        meta = json.loads(path.read_text(encoding='utf8'))
        if meta.get('status') == 'complete_sequence' and (not args.max_step or meta['step'] <= args.max_step):
            by_step[meta['step']].append((path.parent, meta))
    pairs, samples, steps = [], [], []
    for step, entries in sorted(by_step.items()):
        if len(entries) != 8:
            continue
        if not (RUN / 'updates' / f'step_{step:04d}.npz').is_file():
            continue
        groups = defaultdict(list)
        for path, meta in entries:
            groups[meta['pair_id']].append((path, meta))
        if len(groups) != 2 or any({m['operation'] for _, m in v} != set(OPS) for v in groups.values()):
            raise ValueError('Unexpected matched batch at step ' + str(step))
        vecs = []
        for path, meta in sorted(entries, key=lambda entry: entry[1]['sequence_in_batch']):
            g = mean_gradient(path, meta)
            total_energy = float(np.dot(g, g))
            locations = {}
            for name, c in selected.items():
                matrix = g[c['start']:c['end']].reshape(c['shape'])
                row_energy = np.einsum('ij,ij->i', matrix, matrix)
                order = np.argsort(row_energy)[-5:][::-1]
                module_energy = float(np.sum(row_energy))
                locations[name] = {
                    'module_share_of_selected_gradient_squared_norm': module_energy / total_energy if total_energy else None,
                    'top_rows': [{'row': int(i),
                                  'share_of_selected_gradient_squared_norm': float(row_energy[i] / total_energy) if total_energy else None,
                                  'share_of_module_gradient_squared_norm': float(row_energy[i] / module_energy) if module_energy else None}
                                 for i in order],
                }
            info = {key: meta[key] for key in ('step', 'sequence_in_batch', 'pair_id', 'operation', 'task_family', 'language', 'target_tokens')}
            info.update({'mean_gradient_l2': float(np.linalg.norm(g)), 'locations': locations})
            samples.append(info)
            vecs.append((meta, g))
        for i in range(len(vecs)):
            m1, g1 = vecs[i]
            for j in range(i + 1, len(vecs)):
                m2, g2 = vecs[j]
                if m1['pair_id'] == m2['pair_id']:
                    relation = 'same_material_different_function'
                elif m1['operation'] == m2['operation']:
                    relation = 'different_material_same_function'
                else:
                    relation = 'different_material_different_function'
                c = selected['layer_11/q_proj/lora_B']
                q20 = selected['layer_20/q_proj/lora_B']
                row_width = q20['shape'][1]
                row_start = q20['start'] + 252 * row_width
                row1, row2 = g1[row_start:row_start + row_width], g2[row_start:row_start + row_width]
                pairs.append({'step': step, 'relation': relation,
                    'function_a': m1['operation'], 'function_b': m2['operation'],
                    'sample_id_a': m1['sample_id'], 'sample_id_b': m2['sample_id'],
                    'pair_id_a': m1['pair_id'], 'pair_id_b': m2['pair_id'],
                    'family_a': m1['task_family'], 'family_b': m2['task_family'],
                    'cosine_seven_selected_layers': cosine(g1, g2),
                    'cosine_layer_11_q_lora_B': cosine(g1[c['start']:c['end']], g2[c['start']:c['end']]),
                    'cosine_layer_20_q_lora_B_row_252': cosine(row1, row2),
                    'row_252_gradient_l2_a': float(np.linalg.norm(row1)),
                    'row_252_gradient_l2_b': float(np.linalg.norm(row2))})
        steps.append(step)
        print('MATCHED_ANALYZED_STEP', step, flush=True)
    by_relation = defaultdict(list)
    by_operation_pair = defaultdict(list)
    for pair in pairs:
        if pair['cosine_seven_selected_layers'] is not None:
            by_relation[pair['relation']].append(pair['cosine_seven_selected_layers'])
        if pair['relation'] == 'same_material_different_function' and pair['cosine_layer_20_q_lora_B_row_252'] is not None:
            by_operation_pair[pair['function_a'] + '/' + pair['function_b']].append(pair['cosine_layer_20_q_lora_B_row_252'])
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'steps': steps, 'completed_batch_count': len(steps), 'sample_count': len(samples),
        'pairs': len(pairs),
        'descriptive_pair_cosine_medians': {k: float(np.median(v)) for k, v in by_relation.items()},
        'same_material_row_252_cosine_by_function_pair': {k: {
            'count': len(v), 'p10': float(np.quantile(v, .1)), 'median': float(np.median(v)),
            'p90': float(np.quantile(v, .9))} for k, v in sorted(by_operation_pair.items())},
        'limitations': [
            'Exploratory mean gradients over whole target sequences; not discovered spans.',
            'Different examples in one batch share parameters but not dropout or prompt/answer formats.',
            'Pairs from the same batch and templates are correlated; these medians are not significance tests.',
            'Layerwise LoRA coordinates depend on initialization and parameterization, and are not neurons.',
            'Different training steps have different parameter states; do not compare them as one shared state.',
            'Per-token gradients have finite-precision reconstruction error relative to the training backward pass.',
            'Layer 20 row 252 was selected based on earlier exploratory observations, not independently confirmed.',
        ],
        'samples': samples, 'pair_records': pairs,
    }
    (dest / 'matched_location_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print('MATCHED_RESULT', json.dumps({key: report[key] for key in ('completed_batch_count', 'sample_count', 'pairs', 'descriptive_pair_cosine_medians')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
