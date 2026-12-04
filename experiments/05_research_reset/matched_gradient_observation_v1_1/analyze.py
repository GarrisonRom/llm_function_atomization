#!/usr/bin/env python3
"""Summarize completed matched gradient shards; never open held-out answers."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
EPS = 1e-20


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def unit(v):
    n = np.linalg.norm(v)
    return None if not np.isfinite(n) or n <= EPS else v / n


def describe(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {'n': 0}
    return {'n': int(len(arr)), 'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p05': float(np.quantile(arr, .05)), 'p95': float(np.quantile(arr, .95))}


def calibration(anchors, projections, seed):
    if len(anchors) != len(projections):
        raise ValueError('anchor correspondence mismatch')
    if len(anchors) < 2:
        return {'status': 'insufficient_anchors', 'anchor_count': len(anchors)}
    rng = np.random.default_rng(seed)
    choices = [(i, j) for i in range(len(anchors)) for j in range(i)]
    if len(choices) > 320:
        choices = [choices[i] for i in rng.choice(len(choices), 320, replace=False)]
    exact, projected = [], []
    for i, j in choices:
        a, b = unit(anchors[i]), unit(anchors[j])
        x, y = unit(projections[i]), unit(projections[j])
        if a is None or b is None or x is None or y is None:
            continue
        exact.append(float(np.dot(a, b)))
        projected.append(float(np.dot(x, y)))
    if not exact:
        return {'status': 'no_nonzero_anchor_pairs', 'anchor_count': len(anchors)}
    errors = np.abs(np.asarray(exact) - np.asarray(projected))
    return {'status': 'p95_error_at_most_0.05' if np.quantile(errors, .95) <= .05 else 'p95_error_above_0.05',
            'anchor_count': len(anchors), 'pairs_compared': len(exact),
            'absolute_cosine_error': describe(errors),
            'note': 'Selected pairs of stored exact anchors; does not guarantee uniform error for every vector.'}


def mean_unit(vectors):
    return unit(np.mean(np.asarray(vectors, dtype=np.float32), axis=0)) if vectors else None


def main():
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    grads = base / 'gradients'
    manifest = json.loads((grads / 'manifest.json').read_text(encoding='utf8'))
    if manifest['status'] != 'complete_unreviewed_gradient_observation':
        raise ValueError('gradient run not completed')
    destination = base / 'analysis'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    partial.mkdir(parents=True)

    files = sorted((grads / 'groups').glob('*.npz'))
    if len(files) != manifest['groups']:
        raise ValueError('shard count mismatch')
    same_material = collections.defaultdict(list)
    measures = collections.defaultdict(list)
    train_full = collections.defaultdict(list)
    train_roles = collections.defaultdict(list)
    dev_full, dev_roles = [], []
    exact_full, projected_full, exact_roles, projected_roles = [], [], [], []
    pair_ids, zero = set(), collections.Counter()

    for file_index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes())
            records, full = meta['records'], archive['full_sketches']
            role_vec, role_owners = archive['role_sketches'], archive['role_sample_indices']
            if meta['pair_id'] in pair_ids:
                raise ValueError('duplicate pair id in shards')
            pair_ids.add(meta['pair_id'])
            if (len(records) != 4 or tuple(r['operation'] for r in records) != OPS or
                    full.shape != (4, cfg['projection_dimensions']) or
                    role_vec.ndim != 2 or role_vec.shape[1] != cfg['projection_dimensions'] or
                    len(role_vec) != len(role_owners) or
                    not np.isfinite(full).all() or not np.isfinite(role_vec).all()):
                raise ValueError('invalid gradient shard ' + str(path))
            family, split = meta['family'], meta['split']
            vectors = [unit(full[i]) for i in range(4)]
            for i, row in enumerate(records):
                if row['pair_id'] != meta['pair_id'] or row['split'] != split or row['task_family'] != family:
                    raise ValueError('shard metadata mismatch')
                op = OPS[i]
                if vectors[i] is None:
                    zero[(split, family, op, 'full')] += 1
                measures[(split, family, op, 'loss')].append(row['loss'])
                measures[(split, family, op, 'full_gradient_l2')].append(row['gradient_l2'])
                measures[(split, family, op, 'prompt_tokens')].append(row['prompt_tokens'])
                measures[(split, family, op, 'target_tokens')].append(row['target_tokens_with_eos'])
                measures[(split, family, op, 'decomposition_relative_l2_error')].append(row['decomposition_relative_l2_error'])
                for region, sensitivity in row['input_region_sensitivity'].items():
                    measures[(split, family, op, 'input_region_tokens/' + region)].append(sensitivity['tokens'])
                    measures[(split, family, op, 'input_region_mean_token_sensitivity/' + region)].append(sensitivity['mean_token_l2'])
                    measures[(split, family, op, 'input_region_sum_token_sensitivity/' + region)].append(sensitivity['sum_token_l2'])
                stratum = (family, row['source_dataset'], row['language'])
                if vectors[i] is not None:
                    if split == 'candidate_train':
                        train_full[('overall', op)].append(vectors[i])
                        train_full[('family', family, op)].append(vectors[i])
                        train_full[('stratum', *stratum, op)].append(vectors[i])
                    else:
                        dev_full.append((stratum, op, vectors[i]))
            for i, left in enumerate(OPS):
                for j, right in enumerate(OPS):
                    if vectors[i] is not None and vectors[j] is not None:
                        same_material[(split, family, left, right)].append(float(np.dot(vectors[i], vectors[j])))

            offset = 0
            for i, row in enumerate(records):
                for role in row['roles']:
                    if offset >= len(role_vec) or int(role_owners[offset]) != i:
                        raise ValueError('role order mismatch')
                    rv = unit(role_vec[offset]); role_name = role['role']; op = OPS[i]
                    measures[(split, family, op, 'role_tokens/' + role_name)].append(role['tokens'])
                    measures[(split, family, op, 'role_gradient_l2/' + role_name)].append(role['gradient_l2'])
                    if rv is None:
                        zero[(split, family, op, role_name)] += 1
                    else:
                        if vectors[i] is not None:
                            measures[(split, family, op, 'role_vs_full_cosine/' + role_name)].append(float(np.dot(rv, vectors[i])))
                        skey = (family, row['source_dataset'], row['language'], op, role_name)
                        if split == 'candidate_train':
                            train_roles[skey].append(rv)
                        else:
                            dev_roles.append((skey, rv))
                    offset += 1
            if offset != len(role_vec):
                raise ValueError('unused role gradients')

            for index, vec in zip(archive['exact_full_indices'], archive['exact_full'], strict=True):
                exact_full.append(vec); projected_full.append(full[int(index)].copy())
            role_start = np.cumsum([0] + [len(row['roles']) for row in records])
            for index, vec in zip(archive['exact_role_indices'], archive['exact_roles'], strict=True):
                i = int(index)
                target = records[i]['role_anchor']
                matches = [j for j, role in enumerate(records[i]['roles']) if role['role'] == target]
                if len(matches) != 1:
                    raise ValueError('role anchor missing')
                exact_roles.append(vec)
                projected_roles.append(role_vec[int(role_start[i]) + matches[0]].copy())
        if (file_index + 1) % 500 == 0:
            print('ANALYSIS_READ', file_index + 1, '/', len(files), flush=True)

    full_calibration = calibration(exact_full, projected_full, cfg['sketch_seed'])
    role_calibration = calibration(exact_roles, projected_roles, cfg['sketch_seed'] + 1)
    del exact_full, projected_full, exact_roles, projected_roles
    prototypes = {key: mean_unit(value) for key, value in train_full.items()}
    role_prototypes = {key: mean_unit(value) for key, value in train_roles.items()}
    reference_scores, missing_reference = collections.defaultdict(list), collections.Counter()
    for (family, source, language), op, vector in dev_full:
        for ref_op in OPS:
            for level, key in (
                ('overall', ('overall', ref_op)),
                ('family', ('family', family, ref_op)),
                ('same_source_language', ('stratum', family, source, language, ref_op)),
            ):
                ref = prototypes.get(key)
                stat = (level, family, source, language, op, ref_op)
                if ref is None:
                    missing_reference[stat] += 1
                else:
                    reference_scores[stat].append(float(np.dot(vector, ref)))
    role_scores, role_missing = collections.defaultdict(list), collections.Counter()
    for key, vector in dev_roles:
        ref = role_prototypes.get(key)
        if ref is None:
            role_missing[key] += 1
        else:
            role_scores[key].append(float(np.dot(vector, ref)))

    def summary_map(items):
        return [{'keys': list(key), **describe(values)} for key, values in sorted(items.items())]
    report = {
        'status': 'complete_descriptive_not_causal',
        'gradient_manifest_sha256': sha(grads / 'manifest.json'), 'analysis_script_sha256': sha(Path(__file__)),
        'groups': len(pair_ids), 'samples': len(pair_ids) * 4,
        'full_sketch_validation': full_calibration, 'role_sketch_validation': role_calibration,
        'same_material_cosines_by_split_family_and_operation': summary_map(same_material),
        'development_to_training_reference_cosines': summary_map(reference_scores),
        'development_missing_reference_counts': [{'keys': list(k), 'count': v} for k, v in sorted(missing_reference.items())],
        'development_role_to_training_role_cosines': summary_map(role_scores),
        'development_role_missing_reference_counts': [{'keys': list(k), 'count': v} for k, v in sorted(role_missing.items())],
        'sample_and_role_measurements': summary_map(measures),
        'zero_gradient_counts': [{'keys': list(k), 'count': v} for k, v in sorted(zero.items())],
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': ['Same material does not equal isolated operation: instructions, choices and output formats differ.',
                        'Mean per-family and source-language prototypes are exploratory, not proof of functional independence.',
                        'Pooled sample pairs are not independently trained models; no causal or performance gain claim.',
                        'CountSketch diagnostics require anchor error checks; anchor coverage is limited.',
                        'Reference answers and character roles are automatic candidates, not independently human reviewed.',
                        'The old SFT checkpoint and the sources may contain related or pretraining material.'],
    }
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('ANALYSIS_COMPLETE', json.dumps({'groups': report['groups'], 'samples': report['samples'],
          'full_calibration': full_calibration, 'role_calibration': role_calibration}), flush=True)


if __name__ == '__main__':
    main()
