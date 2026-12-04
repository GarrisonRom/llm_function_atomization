#!/usr/bin/env python3
"""Compare the same saved LoRA row and full recorded gradients within one material.

This is an exploratory positional example; an eight-parameter LoRA row is not
a neuron, and mean sequence gradients are not automatically functional spans.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/online_sft_token_gradients_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')


def cosine(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--first-sequence', type=int, default=0)
    parser.add_argument('--layer', type=int, default=20)
    parser.add_argument('--module', choices=('q_proj', 'v_proj'), default='q_proj')
    parser.add_argument('--row', type=int, default=252)
    args = parser.parse_args()
    if args.first_sequence not in (0, 4) or args.step < 1 or args.layer < 0 or args.row < 0:
        raise ValueError('Invalid step or coordinate')
    coordinates = json.loads((RUN / 'parameter_coordinates.json').read_text(encoding='utf8'))['coordinates']
    needle = f'.layers.{args.layer}.self_attn.{args.module}.lora_B.'
    matches = [c for c in coordinates if needle in c['name']]
    if len(matches) != 1:
        raise ValueError('Coordinate not present in saved parameters')
    coord = matches[0]
    height, width = coord['shape']
    if args.row >= height:
        raise ValueError('Row outside parameter shape')
    row_start = coord['start'] + args.row * width
    records, local, full = [], [], []
    for offset, op in enumerate(OPS):
        path = RUN / 'sequences' / f'step_{args.step:04d}_seq_{args.first_sequence + offset:02d}'
        meta = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
        if meta.get('status') != 'complete_sequence' or meta['operation'] != op:
            raise ValueError('Missing completed operation at ' + str(path))
        array = np.load(path / 'token_gradients.npy', mmap_mode='r')
        if list(array.shape) != meta['gradient_shape']:
            raise ValueError('Gradient shape differs from metadata')
        total = np.zeros(array.shape[1], dtype=np.float64)
        for start in range(0, len(array), 8):
            total += np.sum(array[start:start + 8], axis=0, dtype=np.float64)
        total /= len(array)
        row = total[row_start:row_start + width]
        row_energy = float(np.dot(row, row))
        total_energy = float(np.dot(total, total))
        records.append({'operation': op, 'sample_id': meta['sample_id'], 'pair_id': meta['pair_id'],
                        'task_family': meta['task_family'], 'language': meta['language'],
                        'target_tokens': meta['target_tokens'],
                        'row_average_gradient': [float(x) for x in row],
                        'row_gradient_l2': float(np.linalg.norm(row)),
                        'row_share_of_seven_layer_mean_gradient_squared_norm': row_energy / total_energy if total_energy else None})
        local.append(row.copy())
        full.append(total)
    if len({r['pair_id'] for r in records}) != 1:
        raise ValueError('Examples do not share the same source material')
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'step': args.step,
        'first_sequence': args.first_sequence, 'parameter_name': coord['name'],
        'parameter_shape': coord['shape'], 'row': args.row, 'row_parameter_count': width,
        'samples': records,
        'row_cosine_matrix': [[cosine(a, b) for b in local] for a in local],
        'selected_seven_layers_cosine_matrix': [[cosine(a, b) for b in full] for a in full],
        'matrix_order': list(OPS),
        'limitations': [
            'Single matched material at a single training step; each sample has a different dropout realization.',
            'Gradient vectors average the target-token loss gradients, including EOS; no span segmentation has been applied.',
            'LoRA matrix row is a parameter coordinate, not an identified neuron or causal functional structure.',
            'Row and seven-layer values use different vector spaces; a large cosine difference does not prove a stable mechanism.',
        ],
    }
    dest = RUN / 'analysis/coordinate_examples'
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f'step_{args.step:04d}_seq_{args.first_sequence:02d}_layer_{args.layer}_{args.module}_lora_B_row_{args.row}.json'
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('COORDINATE_EXAMPLE', str(path), flush=True)
    print('JUDGE_CHOOSE_ROW_COSINE', report['row_cosine_matrix'][1][2],
          'SEVEN_LAYER_COSINE', report['selected_seven_layers_cosine_matrix'][1][2], flush=True)


if __name__ == '__main__':
    main()
