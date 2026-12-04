#!/usr/bin/env python3
"""Calibrate and summarize aligned dynamic sample/role probe gradients."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1'))
import analyze

CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unit(a):
    n = float(np.linalg.norm(a))
    if not np.isfinite(n):
        raise ValueError('non-finite gradient')
    return None if n <= 1e-20 else a / n


def dot(a, b):
    return None if a is None or b is None else float(np.dot(a, b))


def describe(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {'n': int(len(arr)), 'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p05': float(np.quantile(arr, .05)), 'p95': float(np.quantile(arr, .95))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    root = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes'
    dest = root / 'analysis_v1_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    records, calibration, source_hashes = {}, {}, {}
    joint_full_exact, joint_full_sketch, joint_role_exact, joint_role_sketch = [], [], [], []
    for op in OPS:
        folder = root / op
        result_path, prov_path = folder / 'result.json', folder / 'provenance.json'
        result, prov = json.loads(result_path.read_text(encoding='utf8')), json.loads(prov_path.read_text(encoding='utf8'))
        if result['status'] != 'complete_unreviewed_dynamic_probes' or sha(prov_path) != result['provenance_sha256']:
            raise ValueError('incomplete dynamic probe: ' + op)
        source_hashes[op] = sha(result_path)
        full_exact, full_sketch, role_exact, role_sketch = [], [], [], []
        seen = set()
        for path in sorted((folder / 'shards').glob('*.npz')):
            step = int(path.name.split('_', 1)[0])
            with np.load(path, allow_pickle=False) as ar:
                meta = json.loads(ar['metadata'].tobytes())
                key = (op, step, meta['pair_id'])
                if key in records or step not in result['steps'] or meta['operation'] != op:
                    raise ValueError('duplicate or mismatched dynamic shard')
                seen.add(key)
                full, role_arrays = ar['full_sketch'].copy(), ar['role_sketches'].copy()
                role_meta = meta['roles']
                if role_arrays.shape != (len(role_meta), cfg['gradient_sketch_dimensions']):
                    raise ValueError('role shape mismatch')
                role_map = {item['role']: unit(role_arrays[i]) for i, item in enumerate(role_meta)}
                if len(role_map) != len(role_meta):
                    raise ValueError('duplicate role')
                records[key] = {'meta': meta, 'full': unit(full), 'roles': role_map}
                if ar['exact_full'].size:
                    full_exact.append(ar['exact_full'].copy()); full_sketch.append(full)
                if ar['exact_role'].size:
                    role_name = meta['role_anchor']
                    ix = [i for i, item in enumerate(role_meta) if item['role'] == role_name]
                    if len(ix) != 1:
                        raise ValueError('role anchor mismatch')
                    role_exact.append(ar['exact_role'].copy()); role_sketch.append(role_arrays[ix[0]].copy())
        if len(seen) != result['records'] or len(seen) != 450:
            raise ValueError('unexpected dynamic record count')
        full_cal = analyze.calibration(full_exact, full_sketch, cfg['gradient_sketch_seed'] + OPS.index(op) * 2)
        role_cal = analyze.calibration(role_exact, role_sketch, cfg['gradient_sketch_seed'] + OPS.index(op) * 2 + 1)
        calibration[op] = {'full': full_cal, 'roles': role_cal}
        # Additional mixed-operation anchor pool checks whether the same sketch
        # supports cross-adapter comparisons. Six anchors per operation keep
        # memory bounded and remain a limited exploratory calibration.
        joint_full_exact.extend(full_exact[:6]); joint_full_sketch.extend(full_sketch[:6])
        joint_role_exact.extend(role_exact[:6]); joint_role_sketch.extend(role_sketch[:6])

    joint_calibration = {
        'full': analyze.calibration(joint_full_exact, joint_full_sketch, cfg['gradient_sketch_seed'] + 90),
        'roles': analyze.calibration(joint_role_exact, joint_role_sketch, cfg['gradient_sketch_seed'] + 91),
    }

    buckets, missing = defaultdict(list), Counter()
    split_pairs = defaultdict(set)
    for (op, step, pair), rec in records.items():
        split_pairs[(op, step, rec['meta']['split'])].add(pair)
    for stage in (0, 313, 626):
        for split in ('candidate_train', 'candidate_validation'):
            sets = [split_pairs[(op, stage, split)] for op in OPS]
            if not sets or any(item != sets[0] for item in sets[1:]):
                raise ValueError('probe materials not aligned across operations')
            for pair in sorted(sets[0]):
                for a in OPS:
                    left = records[(a, stage, pair)]
                    family = left['meta']['task_family']
                    for b in OPS:
                        right = records[(b, stage, pair)]
                        key = ('cross_operation', split, family, str(stage), a, b)
                        value = None
                        if (joint_calibration['full']['status'] == 'p95_error_at_most_0.05'
                                and calibration[a]['full']['status'] == 'p95_error_at_most_0.05'
                                and calibration[b]['full']['status'] == 'p95_error_at_most_0.05'):
                            value = dot(left['full'], right['full'])
                        if value is None: missing[key] += 1
                        else: buckets[key].append(value)
    for op in OPS:
        for split in ('candidate_train', 'candidate_validation'):
            for pair in sorted(split_pairs[(op, 0, split)]):
                first, middle, last = [records[(op, step, pair)] for step in (0, 313, 626)]
                family = first['meta']['task_family']
                for other, label in ((middle, '0_to_313'), (last, '0_to_626'), (last, '313_to_626')):
                    source = middle if label == '313_to_626' else first
                    key = ('within_operation_full', split, family, op, label)
                    val = dot(source['full'], other['full']) if calibration[op]['full']['status'] == 'p95_error_at_most_0.05' else None
                    if val is None: missing[key] += 1
                    else: buckets[key].append(val)
                    for role in sorted(set(source['roles']) | set(other['roles'])):
                        rkey = ('within_operation_role', split, family, op, role, label)
                        val = (dot(source['roles'].get(role), other['roles'].get(role))
                               if calibration[op]['roles']['status'] == 'p95_error_at_most_0.05' else None)
                        if val is None: missing[rkey] += 1
                        else: buckets[rkey].append(val)
    partial.mkdir(parents=True)
    result = {'status': 'complete_descriptive_not_causal', 'records': len(records), 'calibration': calibration,
              'joint_cross_adapter_calibration': joint_calibration,
              'summary': [{'keys': list(key), **describe(values)} for key, values in sorted(buckets.items())],
              'missing': [{'keys': list(key), 'count': count} for key, count in sorted(missing.items())],
              'source_results_sha256': source_hashes, 'script_sha256': sha(Path(__file__)),
              'limitations': ['Probes recomputed in eval mode; they are not actual dropout-mode update gradients.',
                  'Different adapters and stages have different parameter values despite aligned coordinate names.',
                  'Only 20 train and 10 development materials per family per operation.',
                  'Role labels and target answers are automatic and incompletely reviewed.',
                  'Finite CountSketch anchors do not guarantee every cosine.',
                  'No final-test answers were read.']}
    (partial / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('DYNAMIC_PROBE_ANALYSIS_COMPLETE', json.dumps({'records': len(records),
          'calibration': {op: {kind: value['status'] for kind, value in item.items()}
                          for op, item in calibration.items()}}), flush=True)


if __name__ == '__main__':
    main()
