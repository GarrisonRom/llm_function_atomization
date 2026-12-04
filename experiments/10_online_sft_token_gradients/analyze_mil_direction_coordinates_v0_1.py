#!/usr/bin/env python3
"""Describe saved direction vectors and their differences in Q/V LoRA coordinates.

These are parameterized adapter directions, not identified base-model neurons.
This CPU analysis does not change or train the model.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
MIL = BASE / 'unlabeled_span_mil_v0_1'
COORDINATES = BASE / 'overlapping_span_sft_scaled_v0_2/parameter_coordinates.json'
OUTPUT = MIL / 'direction_sft/direction_coordinate_analysis_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
METHODS = ('supervised', 'unsupervised', 'random')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def describe(vector, blocks):
    vector = np.asarray(vector, dtype=np.float64)
    square = float(vector @ vector)
    if not np.isfinite(square) or square <= 1e-25:
        raise ValueError('zero or nonfinite direction')
    layers = defaultdict(float)
    modules = defaultdict(float)
    for block in blocks:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', block['name'])
        if not match:
            raise ValueError('unexpected parameter name: ' + block['name'])
        a, b = block['start'], block['end']
        energy = float(vector[a:b] @ vector[a:b]) / square
        layers[match.group(1)] += energy
        modules[match.group(2) + '.lora_' + match.group(3)] += energy
    ends = [b['end'] for b in blocks]
    largest = np.argpartition(np.abs(vector), -10)[-10:]
    largest = sorted((int(i) for i in largest), key=lambda i: -abs(vector[i]))
    coordinates = []
    for index in largest:
        block = blocks[bisect.bisect_right(ends, index)]
        coordinates.append({'parameter': block['name'],
                            'index_in_parameter': [int(i) for i in np.unravel_index(index - block['start'], block['shape'])],
                            'value': float(vector[index]), 'squared_energy_fraction': float(vector[index]**2 / square)})
    return {'l2_norm': square**.5, 'layer_squared_energy_fraction': dict(layers),
            'module_squared_energy_fraction': dict(modules), 'largest_coordinates': coordinates}


def main():
    if OUTPUT.exists():
        raise FileExistsError('refusing to overwrite ' + str(OUTPUT))
    layout = json.loads(COORDINATES.read_text(encoding='utf8'))
    blocks = layout['coordinates']
    if layout['selected_count'] != layout['total_trainable_count'] or blocks[-1]['end'] != layout['selected_count']:
        raise ValueError('incomplete adapter coordinate layout')
    directions = {}
    digests = {}
    for method in METHODS:
        directory = MIL / 'direction_sft' / (method + '_selected')
        path = directory / 'directions.npz'
        plan = json.loads((directory / 'plan.json').read_text(encoding='utf8'))
        if plan['directions_sha256'] != sha(path) or plan['coordinates_sha256'] != sha(COORDINATES):
            raise ValueError('direction or coordinate provenance changed: ' + method)
        with np.load(path, allow_pickle=False) as data:
            directions[method] = {op: data[op].copy() for op in OPS}
        digests[method] = sha(path)
    result = {}
    for op in OPS:
        vectors = {m: directions[m][op] for m in METHODS}
        if any(v.shape != (layout['selected_count'],) for v in vectors.values()):
            raise ValueError('unexpected direction shape: ' + op)
        descriptions = {m: describe(vectors[m], blocks) for m in METHODS}
        if any(abs(value['l2_norm'] - 1) > 1e-5 for value in descriptions.values()):
            raise ValueError('directions are not unit vectors: ' + op)
        comparisons = {}
        for other in ('unsupervised', 'random'):
            a = vectors['supervised'].astype(np.float64)
            b = vectors[other].astype(np.float64)
            cosine = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            comparisons['supervised_minus_' + other] = {'cosine': cosine,
                                                        'difference': describe(a - b, blocks)}
        result[op] = {'directions': descriptions, 'comparisons': comparisons}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('x', encoding='utf8', newline='\n') as stream:
        json.dump({'status': 'complete_exploratory', 'results': result,
                   'direction_sha256': digests, 'coordinates_sha256': sha(COORDINATES),
                   'script_sha256': sha(Path(__file__)),
                   'limitations': ['Coordinates refer only to the captured Q/V LoRA parameters.',
                     'The squared-energy fractions locate vector magnitude, not functional causality.',
                     'Differences between selected and random directions do not establish a functional signal.',
                     'The underlying capture confounds function with task and includes several SFT checkpoints.']},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('DIRECTION_COORDINATE_ANALYSIS_COMPLETE', OUTPUT, flush=True)


if __name__ == '__main__':
    main()
