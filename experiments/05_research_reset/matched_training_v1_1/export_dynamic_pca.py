#!/usr/bin/env python3
"""Project matched checkpoint gradient sketches on train-fitted common PCA axes.

This is a descriptive CPU-only projection of existing teacher-forced probes.
The basis for each scope is fitted jointly on the three *training-probe* stages;
development samples are only transformed. No final-test data are read.
"""
from __future__ import annotations

import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes'
DEST = BASE / 'pca_projection_v1_1'
OPS = ('produce', 'judge', 'choose', 'change')
STAGES = (0, 313, 626)
FOCUS = {'produce': 'answer', 'judge': 'conclusion', 'choose': 'decision', 'change': 'modified_content'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(value):
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm):
        raise ValueError('nonfinite sketch norm')
    return None if norm <= 1e-20 else np.asarray(value / norm, dtype=np.float32)


def train_pca(matrix, seed):
    """Randomized rank-2 PCA, with variance measured on the complete train set."""
    mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = matrix - mean
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((centered.shape[1], 14)).astype(np.float32)
    q, _ = np.linalg.qr(centered @ omega, mode='reduced')
    for _ in range(6):
        z, _ = np.linalg.qr(centered.T @ q, mode='reduced')
        q, _ = np.linalg.qr(centered @ z, mode='reduced')
    _, _, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    basis = vt[:2].copy()
    for component in basis:
        if component[np.argmax(np.abs(component))] < 0:
            component *= -1
    projected = centered @ basis.T
    total = float(np.einsum('ij,ij->', centered, centered, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise ValueError('invalid centered variance')
    ratio = np.sum(projected.astype(np.float64)**2, axis=0) / total
    return mean, basis, ratio


def main():
    analysis_path = BASE / 'analysis_v1_1/summary.json'
    distribution_path = BASE / 'distribution_v1_1/summary.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    distribution = json.loads(distribution_path.read_text(encoding='utf8'))
    if (analysis['status'] != 'complete_descriptive_not_causal'
            or distribution['source_analysis_sha256'] != sha(analysis_path)):
        raise ValueError('dynamic analysis provenance mismatch')
    for kind in ('full', 'roles'):
        if analysis['joint_cross_adapter_calibration'][kind]['status'] != 'p95_error_at_most_0.05':
            raise ValueError('joint sketch calibration failed: ' + kind)
        for op in OPS:
            if analysis['calibration'][op][kind]['status'] != 'p95_error_at_most_0.05':
                raise ValueError('sketch calibration failed: ' + op + '/' + kind)
    partial = DEST.with_name(DEST.name + '.partial')
    if DEST.exists() or partial.exists():
        raise FileExistsError(DEST)
    inputs, vectors, missing, source_hash = {}, {'full': [], 'focus': []}, Counter(), hashlib.sha256()
    for op in OPS:
        folder = BASE / op
        result_path = folder / 'result.json'
        result = json.loads(result_path.read_text(encoding='utf8'))
        if (result['status'] != 'complete_unreviewed_dynamic_probes'
                or sha(result_path) != analysis['source_results_sha256'][op]
                or sha(folder / 'provenance.json') != result['provenance_sha256']):
            raise ValueError('dynamic source mismatch: ' + op)
        paths = sorted((folder / 'shards').glob('*.npz'))
        if len(paths) != 450:
            raise ValueError('unexpected shard count: ' + op)
        inputs[op] = sha(result_path)
        for path in paths:
            stage = int(path.name.split('_', 1)[0])
            with np.load(path, allow_pickle=False) as archive:
                meta_bytes = archive['metadata'].tobytes()
                meta = json.loads(meta_bytes)
                full_raw = archive['full_sketch']
                role_raw = archive['role_sketches']
                names = [entry['role'] for entry in meta['roles']]
                if (stage not in STAGES or meta['operation'] != op or full_raw.shape != (4096,)
                        or role_raw.shape != (len(names), 4096) or len(set(names)) != len(names)):
                    raise ValueError('invalid shard: ' + str(path))
                source_hash.update((op + '/' + path.name + '\n').encode())
                source_hash.update(meta_bytes)
                source_hash.update(full_raw.tobytes())
                source_hash.update(role_raw.tobytes())
                selected = {'full': unit(full_raw), 'focus': unit(role_raw[names.index(FOCUS[op])])
                            if FOCUS[op] in names else None}
                record = {'stage': stage, 'split': meta['split'], 'operation': op,
                          'sample_id': meta['sample_id'], 'pair_id': meta['pair_id'],
                          'task_family': meta['task_family'], 'source_dataset': meta['source_dataset'],
                          'language': meta['language']}
                if record['split'] not in ('candidate_train', 'candidate_validation'):
                    raise ValueError('unexpected split')
                for kind, value in selected.items():
                    if value is None:
                        missing[(kind, stage, record['split'], op)] += 1
                    else:
                        vectors[kind].append((record, value))
    partial.mkdir(parents=True)
    summary = {'status': 'complete_descriptive_not_causal',
               'source_analysis_sha256': sha(analysis_path), 'source_distribution_sha256': sha(distribution_path),
               'source_results_sha256': inputs, 'used_shard_data_sha256': source_hash.hexdigest(),
               'script_sha256': sha(Path(__file__)), 'dimensions': 4096,
               'basis_fitting': 'unit-normalized candidate-training gradients pooled across three checkpoints',
               'algorithm': 'randomized centered rank-2 PCA, oversamples=12, power_iterations=6',
               'seed': 20261119, 'roles': FOCUS,
               'missing': [{'keys': list(k), 'n': v} for k, v in sorted(missing.items())], 'scopes': {},
               'limitations': ['Projection shows only two dimensions, not the full gradient distribution.',
                   'Each scope has its own basis; stages share axes within a scope.',
                   'Different operation adapters have different parameter values after step 0.',
                   'Repeated materials and checkpoints are not independent observations.',
                   'Role labels and target answers are automatic and incompletely reviewed.',
                   'Sketch calibration uses limited exact anchors.',
                   'Teacher-forced eval gradients are not training-mode batch updates.']}
    for kind in ('full', 'focus'):
        records = vectors[kind]
        train = [i for i, (meta, _) in enumerate(records) if meta['split'] == 'candidate_train']
        dev = [i for i, (meta, _) in enumerate(records) if meta['split'] == 'candidate_validation']
        if len(train) < 1000 or len(dev) < 500:
            raise ValueError('insufficient valid gradients in ' + kind)
        matrix = np.stack([vector for _, vector in records])
        mean, basis, ratios = train_pca(matrix[train], seed=20261119)
        xy = (matrix - mean) @ basis.T
        if not np.isfinite(xy).all():
            raise ValueError('nonfinite projection')
        basis_path = partial / ('basis_' + kind + '.npz')
        np.savez_compressed(basis_path, mean=mean, components=basis, train_variance_ratio=ratios)
        projection_path = partial / (kind + '_projection.jsonl')
        with projection_path.open('x', encoding='utf8', newline='\n') as stream:
            for (meta, _), point in zip(records, xy, strict=True):
                stream.write(json.dumps({**meta, 'pca1': float(point[0]), 'pca2': float(point[1])},
                                        ensure_ascii=False, separators=(',', ':')) + '\n')
        summary['scopes'][kind] = {'training_vectors': len(train), 'development_vectors': len(dev),
                                   'train_explained_variance_ratio': ratios.tolist(),
                                   'projection_sha256': sha(projection_path), 'basis_sha256': sha(basis_path)}
    (partial / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, DEST)
    print('DYNAMIC_PCA_COMPLETE', json.dumps({'scopes': summary['scopes'], 'missing': summary['missing']}), flush=True)


if __name__ == '__main__':
    main()
