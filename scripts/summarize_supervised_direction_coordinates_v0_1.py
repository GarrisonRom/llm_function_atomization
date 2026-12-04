#!/usr/bin/env python3
"""Describe saved supervised span-update directions in the original LoRA coordinates.

Squared-coordinate shares are descriptive; they do not identify causal
features or neurons.  The directions are stored outputs of the intervention,
not classifier weight vectors or gradients of the base model.
"""
from __future__ import annotations

from collections import defaultdict
import bisect
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
EXP = BASE / 'supervised_guided_sft_v0_1'
COORDS = BASE / 'overlapping_span_sft_scaled_v0_2/parameter_coordinates.json'
OPS = ('produce', 'judge', 'choose', 'change')


def main():
    coord = json.loads(COORDS.read_text(encoding='utf8'))
    blocks = coord['coordinates']
    ends = [block['end'] for block in blocks]
    if any(b['end'] <= b['start'] or int(np.prod(b['shape'])) != b['end'] - b['start'] for b in blocks):
        raise ValueError('invalid parameter coordinates')
    layers = {}
    module = {}
    for block in blocks:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', block['name'])
        if not match:
            raise ValueError('unexpected parameter block ' + block['name'])
        layers[block['name']] = int(match.group(1))
        module[block['name']] = match.group(2) + '.lora_' + match.group(3)
    results = {}
    with np.load(EXP/'directions.npz', allow_pickle=False) as data:
        for operation in OPS:
            vector = data[operation].astype(np.float64)
            if vector.shape != (coord['selected_count'],) or not np.isfinite(vector).all():
                raise ValueError('direction shape or value mismatch')
            squared = vector * vector
            total = float(squared.sum())
            by_layer = defaultdict(lambda: {'squared_norm': 0.0, 'coordinates': 0})
            by_module = defaultdict(lambda: {'squared_norm': 0.0, 'coordinates': 0})
            for block in blocks:
                a, b = block['start'], block['end']
                energy = float(squared[a:b].sum())
                for stats in (by_layer[layers[block['name']]], by_module[module[block['name']]]):
                    stats['squared_norm'] += energy
                    stats['coordinates'] += b-a
            for collection in (by_layer, by_module):
                for item in collection.values():
                    item['squared_norm_share'] = item['squared_norm']/total
                    item['coordinate_share'] = item['coordinates']/len(vector)
                    item['relative_energy_per_coordinate'] = item['squared_norm_share']/item['coordinate_share']
            top = []
            indexes = np.argpartition(np.abs(vector), -10)[-10:]
            for index in sorted((int(x) for x in indexes), key=lambda i: -abs(vector[i])):
                block = blocks[bisect.bisect_right(ends, index)]
                position = [int(x) for x in np.unravel_index(index-block['start'], block['shape'])]
                top.append({'name': block['name'], 'position': position, 'signed_update_direction': float(vector[index])})
            results[operation] = {'norm': float(np.linalg.norm(vector)), 'by_layer': dict(sorted(by_layer.items())),
                                  'by_module': dict(sorted(by_module.items())), 'largest_absolute_coordinates': top}
    print(json.dumps({'limitations': ['single exploratory direction per function',
          'directions combine gradients from changing model checkpoints',
          'labels are weak and source, task and format are confounded',
          'LoRA Q/V parameterization only; coordinate magnitudes are not causal neuron importance'],
          'results': results}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
