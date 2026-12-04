#!/usr/bin/env python3
"""Describe exact span-gradient similarities and LoRA B coordinate locations."""
from collections import defaultdict
from pathlib import Path
import json
import os
import re

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('no finite values')
    return {'n': len(x), 'median': float(np.median(x)), 'q25': float(np.quantile(x, .25)),
            'q75': float(np.quantile(x, .75)), 'mean': float(np.mean(x))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    dest = run / 'direction_analysis_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    rows, vectors, samples, locations = {}, {}, {}, {}
    coords_reference = None
    for op in cfg['operations']:
        folder = run / 'discovery' / op
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        files = [('directions.npz', 'directions_sha256'), ('coordinates.json', 'coordinates_sha256'),
                 ('sample_gradient_primary.npy', 'sample_primary_sha256'), ('sample_gradient_whole.npy', 'sample_whole_sha256')]
        if result.get('status') != 'complete' or result['plan_sha256'] != sha(run / 'plan.json'):
            raise ValueError('discovery incomplete or plan changed')
        if any(sha(folder / file) != result[key] for file, key in files):
            raise ValueError('artifact hash mismatch ' + op)
        coords = json.loads((folder / 'coordinates.json').read_text(encoding='utf8'))
        if coords_reference is not None and coords != coords_reference:
            raise ValueError('inconsistent coordinates')
        coords_reference = coords
        rows[op] = json.loads((folder / 'per_sample.json').read_text(encoding='utf8'))
        with np.load(folder / 'directions.npz') as data:
            vectors[op] = {key: data[key].copy() for key in data.files}
        primary = np.load(folder / 'sample_gradient_primary.npy', mmap_mode='r')
        whole = np.load(folder / 'sample_gradient_whole.npy', mmap_mode='r')
        if primary.shape != whole.shape or len(primary) != len(rows[op]):
            raise ValueError('sample gradient shape mismatch')
        p_norms = np.linalg.norm(primary, axis=1)
        w_norms = np.linalg.norm(whole, axis=1)
        if np.any(p_norms <= 0) or np.any(w_norms <= 0):
            raise ValueError('zero sample gradient')
        primary_normalized = np.asarray(primary / p_norms[:, None], dtype=np.float32)
        whole_normalized = np.asarray(whole / w_norms[:, None], dtype=np.float32)
        samples[op] = primary_normalized
        within = primary_normalized @ primary_normalized.T
        same_family, different_family = [], []
        for i in range(len(rows[op])):
            for j in range(i + 1, len(rows[op])):
                target = same_family if rows[op][i]['task_family'] == rows[op][j]['task_family'] else different_family
                target.append(float(within[i, j]))
        full_vs_span = np.sum(primary_normalized * whole_normalized, axis=1)
        vec = vectors[op][cfg['primary_role'][op]]
        layer_energy, output_rows = defaultdict(float), []
        for coord in coords:
            matrix = vec[coord['start']:coord['end']].reshape(coord['shape'])
            layer = re.search(r'\.layers\.(\d+)\.', coord['name'])
            if not layer:
                raise ValueError('no layer index')
            layer_energy[int(layer.group(1))] += float(np.sum(matrix.astype(np.float64) ** 2))
            output_rows.extend(np.sum(matrix.astype(np.float64)**2, axis=1).tolist())
        energy = np.sort(np.asarray(output_rows))[::-1]
        locations[op] = {'whole_vs_primary_sample_cosine': stats(full_vs_span),
                         'within_same_family_cosine': stats(same_family),
                         'within_different_family_cosine': stats(different_family),
                         'primary_vs_whole_direction_cosine': float(np.dot(vec, vectors[op]['whole'])),
                         'primary_vs_forward_direction_cosine': float(np.dot(vec, vectors[op]['forward_only'])),
                         'layer_energy_fraction': {str(k): v for k, v in sorted(layer_energy.items())},
                         'top_1_percent_output_rows_energy_fraction': float(energy[:max(1, int(np.ceil(len(energy)*.01)))].sum()/energy.sum()),
                         'top_10_percent_output_rows_energy_fraction': float(energy[:max(1, int(np.ceil(len(energy)*.1)))].sum()/energy.sum()),
                         'output_rows_count': len(energy)}
        del primary, whole, whole_normalized
    reference_pairs = [r['pair_id'] for r in rows[cfg['operations'][0]]]
    if any([r['pair_id'] for r in rows[op]] != reference_pairs for op in cfg['operations']):
        raise ValueError('cross-operation paired sample order differs')
    direction_matrix, cross_sample = {}, {}
    for i, first in enumerate(cfg['operations']):
        direction_matrix[first] = {}
        for second in cfg['operations']:
            direction_matrix[first][second] = float(np.dot(vectors[first][cfg['primary_role'][first]],
                                                           vectors[second][cfg['primary_role'][second]]))
        for second in cfg['operations'][i + 1:]:
            gram = samples[first] @ samples[second].T
            same = np.diag(gram)
            diff = [float(gram[a, b]) for a in range(len(reference_pairs)) for b in range(len(reference_pairs)) if a != b]
            cross_sample[f'{first}__{second}'] = {'same_material': stats(same), 'different_material': stats(diff)}
    judge = vectors['judge']
    judge_roles = [key for key in ('conclusion', 'evidence', 'reason', 'whole', 'forward_only') if key in judge]
    role_matrix = {a: {b: float(np.dot(judge[a], judge[b])) for b in judge_roles} for a in judge_roles}
    result = {'status': 'complete_exploratory', 'operation_directions_cosine': direction_matrix,
              'judge_role_directions_cosine': role_matrix, 'sample_primary_gradient_cosine': cross_sample,
              'within_operation_and_location': locations, 'sample_size_per_operation': len(reference_pairs),
              'limitations': ['Single shared checkpoint and only 40 discovery materials per operation.',
                              'Pairwise cosine values reuse samples and are not independent experimental replicates.',
                              'Output rows refer to LoRA B Q/V projection coordinates, not proven functional neurons.',
                              'Automatic roles and candidate references remain partially unreviewed.',
                              'High alignment is not proof of efficacy or causal mechanism.']}
    path = dest / 'summary.json'
    with path.open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('DIRECTION_ANALYSIS_COMPLETE', path, flush=True)
    print('OPERATION_MATRIX', json.dumps(direction_matrix), flush=True)
    print('JUDGE_ROLE_MATRIX', json.dumps(role_matrix), flush=True)
    for op, value in locations.items():
        print('ROLE_DIAGNOSTIC', op, json.dumps({k: value[k] for k in ('primary_vs_whole_direction_cosine',
                                                                      'primary_vs_forward_direction_cosine',
                                                                      'within_same_family_cosine',
                                                                      'within_different_family_cosine',
                                                                      'top_10_percent_output_rows_energy_fraction')}), flush=True)


if __name__ == '__main__':
    main()
