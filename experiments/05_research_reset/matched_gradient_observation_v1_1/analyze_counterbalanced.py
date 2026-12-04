#!/usr/bin/env python3
"""Analyze within-material counterbalanced gradient comparisons after both runs."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import analyze

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
OPS = ('judge', 'choose')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unit(v):
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm):
        raise ValueError('non-finite gradient norm')
    return None if norm <= 1e-20 else v / norm


def cosine(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


def describe(values):
    if not values:
        return {'n': 0}
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('non-finite statistic')
    return {'n': int(arr.size), 'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p05': float(np.quantile(arr, .05)), 'p25': float(np.quantile(arr, .25)),
            'p75': float(np.quantile(arr, .75)), 'p95': float(np.quantile(arr, .95))}


def role_vector(archive, records, index, wanted):
    offsets = np.cumsum([0] + [len(row['roles']) for row in records])
    roles = records[index]['roles']
    positions = [i for i, item in enumerate(roles) if item['role'] == wanted]
    if len(positions) > 1:
        raise ValueError('duplicate role')
    if not positions:
        return None
    global_index = int(offsets[index]) + positions[0]
    if int(archive['role_sample_indices'][global_index]) != index:
        raise ValueError('role owner mismatch')
    return unit(archive['role_sketches'][global_index])


def add_anchors(archive, records, allowed_indices, full_exact, full_sketch, role_exact, role_sketch):
    for index, vector in zip(archive['exact_full_indices'], archive['exact_full'], strict=True):
        index = int(index)
        if index in allowed_indices:
            full_exact.append(vector.copy())
            full_sketch.append(archive['full_sketches'][index].copy())
    offsets = np.cumsum([0] + [len(row['roles']) for row in records])
    for index, vector in zip(archive['exact_role_indices'], archive['exact_roles'], strict=True):
        index = int(index)
        if index not in allowed_indices:
            continue
        target = records[index]['role_anchor']
        matches = [j for j, item in enumerate(records[index]['roles']) if item['role'] == target]
        if len(matches) != 1:
            raise ValueError('role anchor not found')
        role_exact.append(vector.copy())
        role_sketch.append(archive['role_sketches'][int(offsets[index]) + matches[0]].copy())


def comparisons(vectors):
    result = {
        'judge_valid_vs_invalid': cosine(vectors['j_valid'], vectors['j_invalid']),
        'choose_A_vs_B': cosine(vectors['c_A'], vectors['c_B']),
        'judge_valid_choose_A': cosine(vectors['j_valid'], vectors['c_A']),
        'judge_valid_choose_B': cosine(vectors['j_valid'], vectors['c_B']),
        'judge_invalid_choose_A': cosine(vectors['j_invalid'], vectors['c_A']),
        'judge_invalid_choose_B': cosine(vectors['j_invalid'], vectors['c_B']),
    }
    keys = ('judge_valid_choose_A', 'judge_invalid_choose_B',
            'judge_valid_choose_B', 'judge_invalid_choose_A')
    if all(result[key] is not None for key in keys):
        result['original_alignment_minus_reversed_alignment'] = (
            result[keys[0]] + result[keys[1]] - result[keys[2]] - result[keys[3]]) / 2
    else:
        result['original_alignment_minus_reversed_alignment'] = None
    return result


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    original = base / 'gradients'
    alt_base = base / 'counterbalanced_observation_v1_1'
    alternative = alt_base / 'gradients'
    orig_path, alt_path = original / 'manifest.json', alternative / 'manifest.json'
    orig_manifest, alt_manifest = json.loads(orig_path.read_text(encoding='utf8')), json.loads(alt_path.read_text(encoding='utf8'))
    original_analysis = json.loads((base / 'analysis/summary.json').read_text(encoding='utf8'))
    if (orig_manifest['status'] != 'complete_unreviewed_gradient_observation'
            or alt_manifest['status'] != 'complete_unreviewed_counterbalanced_gradient_observation'
            or alt_manifest['provenance']['original_gradient_manifest_sha256'] != sha(orig_path)
            or original_analysis['gradient_manifest_sha256'] != sha(orig_path)):
        raise ValueError('original and alternative manifests mismatch')
    destination = alt_base / 'analysis'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    paths = sorted((alternative / 'groups').glob('*.npz'))
    if len(paths) != alt_manifest['groups']:
        raise ValueError('counterbalanced shard count mismatch')
    seen, rows = set(), []
    full_exact, full_sketch, role_exact, role_sketch = [], [], [], []
    for file_index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as ar, np.load(original / 'groups' / path.name, allow_pickle=False) as br:
            ameta, bmeta = json.loads(ar['metadata'].tobytes()), json.loads(br['metadata'].tobytes())
            arows, brows = ameta['records'], bmeta['records']
            if (ameta['pair_id'] in seen or ameta['pair_id'] != bmeta['pair_id']
                    or ameta['split'] != bmeta['split'] or ameta['family'] != bmeta['family']
                    or tuple(r['operation'] for r in arows) != OPS
                    or ar['full_sketches'].shape != (2, cfg['projection_dimensions'])
                    or br['full_sketches'].shape != (4, cfg['projection_dimensions'])
                    or not np.isfinite(ar['full_sketches']).all() or not np.isfinite(br['full_sketches']).all()):
                raise ValueError('invalid matched alternate shard')
            seen.add(ameta['pair_id'])
            orig_indices = []
            for row in arows:
                matches = [i for i, item in enumerate(brows) if item['sample_id'] == row['original_sample_id']]
                if len(matches) != 1:
                    raise ValueError('original gradient not found')
                index = matches[0]
                other = brows[index]
                if (other['operation'] != row['operation'] or other['source_dataset'] != row['source_dataset']
                        or other['language'] != row['language'] or other['material_sha256'] != row['material_sha256']
                        or other['group_keys'] != row['group_keys']):
                    raise ValueError('original and alternate material provenance mismatch')
                orig_indices.append(index)
            if ({arows[0]['original_intervention_value'], arows[0]['intervention_value']} != {'valid', 'invalid'}
                    or {arows[1]['original_intervention_value'], arows[1]['intervention_value']} != {'A', 'B'}):
                raise ValueError('control factor conditions mismatch')
            full, roles = {}, {}
            for index, row in enumerate(arows):
                orig_index = orig_indices[index]
                prefix = 'j_' if row['operation'] == 'judge' else 'c_'
                role_name = 'conclusion' if row['operation'] == 'judge' else 'decision'
                full[prefix + row['intervention_value']] = unit(ar['full_sketches'][index])
                full[prefix + row['original_intervention_value']] = unit(br['full_sketches'][orig_index])
                roles[prefix + row['intervention_value']] = role_vector(ar, arows, index, role_name)
                roles[prefix + row['original_intervention_value']] = role_vector(br, brows, orig_index, role_name)
            add_anchors(ar, arows, {0, 1}, full_exact, full_sketch, role_exact, role_sketch)
            add_anchors(br, brows, set(orig_indices), full_exact, full_sketch, role_exact, role_sketch)
            rows.append({'pair_id': ameta['pair_id'], 'split': ameta['split'], 'family': ameta['family'],
                         'source': arows[0]['source_dataset'], 'language': arows[0]['language'],
                         'full_gradient': comparisons(full), 'candidate_label_role_gradient': comparisons(roles)})
        if (file_index + 1) % 500 == 0:
            print('COUNTERBALANCED_ANALYSIS_READ', file_index + 1, '/', len(paths), flush=True)
    if len(seen) != alt_manifest['groups']:
        raise ValueError('counterbalanced group count mismatch')
    full_cal = analyze.calibration(full_exact, full_sketch, cfg['sketch_seed'] + 11)
    role_cal = analyze.calibration(role_exact, role_sketch, cfg['sketch_seed'] + 12)
    valid = {'full_gradient': full_cal['status'] == 'p95_error_at_most_0.05'
             and original_analysis['full_sketch_validation']['status'] == 'p95_error_at_most_0.05',
             'candidate_label_role_gradient': role_cal['status'] == 'p95_error_at_most_0.05'
             and original_analysis['role_sketch_validation']['status'] == 'p95_error_at_most_0.05'}
    accum, missing = defaultdict(list), Counter()
    for row in rows:
        for scope in ('full_gradient', 'candidate_label_role_gradient'):
            if not valid[scope]:
                continue
            for metric, value in row[scope].items():
                for key in ((row['split'], row['family'], scope, metric),
                            (row['split'], row['family'], row['source'], row['language'], scope, metric)):
                    if value is None:
                        missing[key] += 1
                    else:
                        accum[key].append(value)
    partial.mkdir(parents=True)
    if any(valid.values()):
        with (partial / 'paired_groups.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in sorted(rows, key=lambda item: item['pair_id']):
                for scope in valid:
                    if not valid[scope]:
                        row[scope] = None
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'complete_descriptive_not_causal' if valid['full_gradient'] else 'calibration_failed_no_full_gradient_claim',
              'groups': len(seen), 'original_manifest_sha256': sha(orig_path), 'alternate_manifest_sha256': sha(alt_path),
              'analysis_script_sha256': sha(Path(__file__)), 'full_sketch_validation': full_cal,
              'role_sketch_validation': role_cal, 'validated_scope': valid,
              'summary': [{'keys': list(key), **describe(values)} for key, values in sorted(accum.items())],
              'missing_counts': [{'keys': list(key), 'count': count} for key, count in sorted(missing.items())],
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Each factorial comparison reuses the same material and is not independent training.',
                              'Interventions jointly change input candidates and target tokens, not just abstract function.',
                              'The model was not updated and no generated task performance was measured.',
                              'Automatic labels and roles need human review; source-specific templates remain.',
                              'Sketch anchors cover a limited subset; not a uniform error guarantee.',
                              'No final-test answers were read.']}
    pair_file = partial / 'paired_groups.jsonl'
    if pair_file.exists():
        report['paired_groups_sha256'] = sha(pair_file)
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('COUNTERBALANCED_ANALYSIS_COMPLETE', json.dumps({'groups': len(seen), 'valid': valid,
          'full_calibration': full_cal, 'role_calibration': role_cal}), flush=True)


if __name__ == '__main__':
    main()
