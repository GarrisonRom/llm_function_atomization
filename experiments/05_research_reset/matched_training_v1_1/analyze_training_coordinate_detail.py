#!/usr/bin/env python3
"""Inspect actual saved SFT anchor gradients at one exploratory Q-LoRA row."""
from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import re

import numpy as np

ROOT = Path.cwd()
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
RUN = BASE / 'ordinary'
OUT = BASE / 'online_sft_gradient_locations_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')
LAYER, MODULE, ROW = 20, 'q_proj', 252


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cos(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / n) if n else None


def main():
    dest = OUT / 'q_layer20_output252_detail.json'
    if dest.exists():
        raise FileExistsError(dest)
    records, vectors = [], {}
    for op in OPS:
        d = RUN / op
        coords = json.loads((d / 'parameter_coordinates.json').read_text(encoding='utf8'))
        offset, selected = 0, None
        for c in coords:
            name, n = c['name'], int(c['elements'])
            if (f'.layers.{LAYER}.self_attn.{MODULE}.lora_B.' in name):
                if selected is not None:
                    raise ValueError('duplicate coordinate block')
                selected = (offset, offset + n, c)
            offset += n
        if selected is None:
            raise ValueError('missing selected coordinate block')
        start, end, c = selected
        shape = c['shape']
        with np.load(d / 'exact_telemetry_anchors.npz', allow_pickle=False) as f:
            steps = f['steps'].tolist()
            for i, step in enumerate(steps):
                grad = f['preclip_gradient'][i]
                update = f['actual_update'][i]
                g = grad[start:end].reshape(shape)[ROW].astype(np.float64)
                u = update[start:end].reshape(shape)[ROW].astype(np.float64)
                total_g = np.dot(grad.astype(np.float64), grad.astype(np.float64))
                total_u = np.dot(update.astype(np.float64), update.astype(np.float64))
                vectors[(op, step)] = g
                records.append({'operation': op, 'step': step, 'parameter_name': c['name'],
                    'parameter_shape': shape, 'row': ROW, 'head_index': ROW // 128,
                    'within_head_coordinate': ROW % 128, 'gradient_vector': g.tolist(),
                    'gradient_l2': float(np.linalg.norm(g)), 'update_l2': float(np.linalg.norm(u)),
                    'gradient_squared_share': float(np.dot(g, g) / total_g),
                    'update_squared_share': float(np.dot(u, u) / total_u),
                    'negative_gradient_vs_update_cosine_within_row': cos(-g, u)})
    pairs = []
    for step in (1, 313, 626):
        for left, right in combinations(OPS, 2):
            pairs.append({'step': step, 'left': left, 'right': right,
                          'cosine': cos(vectors[(left, step)], vectors[(right, step)])})
    report = {'status': 'complete_exploratory', 'selection':
              'row chosen after inspecting top gradient-energy coordinates in the 12 actual training anchors',
              'records': records, 'same_step_cross_function_cosines': pairs,
              'script_sha256': sha(Path(__file__)),
              'limitations': ['This is one data-selected LoRA B output row of eight factor parameters.',
                'Each record comes from one batch; no token or span gradient was saved.',
                'Only step 1 starts from the same adapter weights; dropout and batch contents differ.',
                'A large gradient share is not evidence of a functional neuron or causal utility.',
                'Within-row gradient and update directions do not cover other model coordinates.']}
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    for item in records:
        print('COORDINATE', item['operation'], item['step'],
              'gradient_percent', round(100*item['gradient_squared_share'], 4),
              'update_percent', round(100*item['update_squared_share'], 4),
              'negative_gradient_update_cosine', round(item['negative_gradient_vs_update_cosine_within_row'], 4), flush=True)
    for item in pairs:
        if item['step'] == 1:
            print('INITIAL_ROW_COSINE', item['left'], item['right'], round(item['cosine'], 4), flush=True)
    print('COORDINATE_DETAIL_COMPLETE', str(dest), flush=True)


if __name__ == '__main__':
    main()
