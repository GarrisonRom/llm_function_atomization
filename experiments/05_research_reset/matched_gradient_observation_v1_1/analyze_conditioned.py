#!/usr/bin/env python3
"""Compare candidate full gradients across material with restricted reference sets."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('produce', 'judge', 'choose', 'change')
CONDITIONS = ('same_source_language', 'same_format_and_length',
              'different_instruction_same_format_and_length',
              'same_label_format_and_length', 'different_label_format_and_length')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def descriptor(target):
    try:
        value = json.loads(target)
    except (json.JSONDecodeError, TypeError):
        return 'plain_or_other', None
    if not isinstance(value, dict):
        return 'plain_or_other', None
    shape = 'json_keys:' + ','.join(sorted(value))
    found = [(key, value[key]) for key in ('verdict', 'choice', 'decision') if key in value]
    if len(found) != 1 or not isinstance(found[0][1], (str, int, float, bool)):
        return shape, None
    return shape, found[0][0] + '=' + str(found[0][1])


def distribution(values):
    if not values:
        return {'n': 0}
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('non-finite summary values')
    return {'n': int(arr.size), 'mean': float(arr.mean()), 'median': float(np.median(arr)),
            'p05': float(np.quantile(arr, .05)), 'p25': float(np.quantile(arr, .25)),
            'p75': float(np.quantile(arr, .75)), 'p95': float(np.quantile(arr, .95))}


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    data = base / 'data'
    prepared_path = data / 'manifest.json'
    prepared = json.loads(prepared_path.read_text(encoding='utf8'))
    gradient_path = base / 'gradients/manifest.json'
    gradients = json.loads(gradient_path.read_text(encoding='utf8'))
    analysis_path = base / 'analysis/summary.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    if (prepared['config_sha256'] != sha(CONFIG) or gradients['status'] != 'complete_unreviewed_gradient_observation'
            or gradients['provenance']['prepared_manifest_sha256'] != sha(prepared_path)
            or analysis['gradient_manifest_sha256'] != sha(gradient_path)):
        raise ValueError('data, gradients and main analysis do not correspond')
    calibration = analysis['full_sketch_validation']
    if calibration['status'] != 'p95_error_at_most_0.05':
        raise RuntimeError('full-gradient sketch calibration did not meet the p95 error threshold')
    destination = base / 'analysis_conditioned_v1_1'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)

    records = {}
    for split in SPLITS:
        info = prepared['files'][split]
        path = data / info['path']
        if sha(path) != info['sha256']:
            raise ValueError('prepared partition hash mismatch')
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                sample_id = row['sample_id']
                if sample_id in records or row['split'] != split or row['operation'] not in OPS:
                    raise ValueError('duplicate or mispartitioned sample')
                shape, label = descriptor(row['target'])
                records[sample_id] = {
                    'sample_id': sample_id, 'pair_id': row['pair_id'], 'split': split,
                    'family': row['task_family'], 'operation': row['operation'],
                    'source': row['source_dataset'], 'language': row['language'],
                    'instruction_variant': row['instruction_variant'], 'format': shape, 'label': label,
                    'target_tokens': len(row['tokenized']['target_roles']),
                }
    if len(records) != prepared['rows'] or len(records) != gradients['samples']:
        raise ValueError('prepared row count mismatch')

    vectors = {}
    pair_ids = set()
    zero = Counter()
    paths = sorted((base / 'gradients/groups').glob('*.npz'))
    if len(paths) != gradients['groups']:
        raise ValueError('gradient shard count mismatch')
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes())
            full = archive['full_sketches']
            rows = meta['records']
            if (meta['pair_id'] in pair_ids or len(rows) != 4
                    or tuple(row['operation'] for row in rows) != OPS
                    or full.shape != (4, cfg['projection_dimensions']) or not np.isfinite(full).all()):
                raise ValueError('invalid full gradient shard: ' + str(path))
            pair_ids.add(meta['pair_id'])
            for i, row in enumerate(rows):
                item = records.get(row['sample_id'])
                if item is None or row['sample_id'] in vectors:
                    raise ValueError('missing or duplicate gradient sample')
                for record_key, field in (('pair_id', 'pair_id'), ('split', 'split'), ('family', 'task_family'),
                                          ('operation', 'operation'), ('source', 'source_dataset'),
                                          ('language', 'language'), ('instruction_variant', 'instruction_variant')):
                    if item[record_key] != row[field]:
                        raise ValueError('gradient metadata mismatch: ' + field)
                if row['pair_id'] != meta['pair_id'] or row['target_tokens_with_eos'] != item['target_tokens']:
                    raise ValueError('gradient group or target length mismatch')
                norm = float(np.linalg.norm(full[i]))
                if not np.isfinite(norm):
                    raise ValueError('non-finite gradient norm')
                if norm <= 1e-20:
                    vectors[row['sample_id']] = None
                    zero[(item['split'], item['family'], item['operation'])] += 1
                else:
                    vectors[row['sample_id']] = full[i].astype(np.float32) / norm
        if (index + 1) % 500 == 0:
            print('CONDITIONED_ANALYSIS_READ', index + 1, '/', len(paths), flush=True)
    if len(vectors) != len(records) or len(pair_ids) != gradients['groups']:
        raise ValueError('gradient coverage mismatch')

    banks = defaultdict(lambda: {'train': [], 'dev': []})
    for sample_id, item in records.items():
        key = (item['family'], item['source'], item['language'], item['operation'])
        banks[key]['train' if item['split'] == 'candidate_train' else 'dev'].append(item)
    accum = defaultdict(lambda: {'scores': [], 'ref_counts': [], 'missing': Counter()})
    per_dev = []
    for key, bank in sorted(banks.items()):
        train = [item for item in bank['train'] if vectors[item['sample_id']] is not None]
        train_matrix = (np.stack([vectors[item['sample_id']] for item in train]) if train
                        else np.empty((0, cfg['projection_dimensions']), dtype=np.float32))
        dev_valid = [item for item in bank['dev'] if vectors[item['sample_id']] is not None]
        dev_matrix = (np.stack([vectors[item['sample_id']] for item in dev_valid]) if dev_valid
                      else np.empty((0, cfg['projection_dimensions']), dtype=np.float32))
        similarities = dev_matrix @ train_matrix.T
        dev_index = {item['sample_id']: i for i, item in enumerate(dev_valid)}
        for item in bank['dev']:
            sample = {'sample_id': item['sample_id'], 'pair_id': item['pair_id'], 'family': item['family'],
                      'operation': item['operation'], 'source': item['source'], 'language': item['language'],
                      'instruction_variant': item['instruction_variant'], 'target_tokens': item['target_tokens'],
                      'format': item['format'], 'label': item['label'], 'conditions': {}}
            tolerance = max(4, math.ceil(.25 * item['target_tokens']))
            shape_length = np.array([ref['format'] == item['format']
                                     and abs(ref['target_tokens'] - item['target_tokens']) <= tolerance
                                     for ref in train], dtype=bool)
            variant_diff = np.array([ref['instruction_variant'] != item['instruction_variant']
                                     for ref in train], dtype=bool)
            label_same = np.array([ref['label'] == item['label'] and ref['label'] is not None
                                   for ref in train], dtype=bool)
            label_different = np.array([ref['label'] != item['label'] and ref['label'] is not None
                                        for ref in train], dtype=bool)
            masks = {
                'same_source_language': np.ones(len(train), dtype=bool),
                'same_format_and_length': shape_length,
                'different_instruction_same_format_and_length': shape_length & variant_diff,
                'same_label_format_and_length': shape_length & label_same,
                'different_label_format_and_length': shape_length & label_different,
            }
            for condition in CONDITIONS:
                groups = [('family', item['family'], item['operation'], condition),
                          ('family_source_language', *key, condition)]
                if item['sample_id'] not in dev_index:
                    result = {'status': 'zero_development_gradient', 'reference_count': 0, 'mean_cosine': None}
                elif condition.startswith(('same_label', 'different_label')) and item['label'] is None:
                    result = {'status': 'development_label_unavailable', 'reference_count': 0, 'mean_cosine': None}
                elif not masks[condition].any():
                    result = {'status': 'no_matching_training_reference', 'reference_count': 0, 'mean_cosine': None}
                else:
                    selected = similarities[dev_index[item['sample_id']], masks[condition]]
                    result = {'status': 'available', 'reference_count': int(len(selected)),
                              'mean_cosine': float(selected.mean())}
                sample['conditions'][condition] = result
                for group in groups:
                    entry = accum[group]
                    if result['status'] == 'available':
                        entry['scores'].append(result['mean_cosine'])
                        entry['ref_counts'].append(result['reference_count'])
                    else:
                        entry['missing'][result['status']] += 1
            per_dev.append(sample)
    summaries = [{'keys': list(key), 'available_development_samples': len(val['scores']),
                  'missing_development_samples': dict(sorted(val['missing'].items())),
                  'per_development_sample_mean_cosine': distribution(val['scores']),
                  'reference_count_per_available_sample': distribution(val['ref_counts'])}
                 for key, val in sorted(accum.items())]
    report = {'status': 'complete_descriptive_not_causal', 'development_samples': len(per_dev),
              'source_gradient_manifest_sha256': sha(gradient_path),
              'main_analysis_sha256': sha(analysis_path), 'prepared_manifest_sha256': sha(prepared_path),
              'analysis_script_sha256': sha(Path(__file__)), 'full_sketch_validation': calibration,
              'summary': summaries, 'zero_sketches': [{'keys': list(k), 'count': v} for k, v in sorted(zero.items())],
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Single fixed checkpoint, Q/V LoRA parameter space and teacher-forced targets.',
                              'CountSketch is approximate; calibration covers only the saved anchors.',
                              'Same source/language/length/label does not control all content or format confounds.',
                              'Different instruction variant is not an unseen template guarantee.',
                              'Labels are candidate references, not validated model predictions.',
                              'Development samples are reused across conditions; no independent training runs or causal claims.',
                              'No final-test answers were read.']}
    partial.mkdir(parents=True)
    with (partial / 'development_scores.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row in sorted(per_dev, key=lambda x: x['sample_id']):
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report['development_scores_sha256'] = sha(partial / 'development_scores.jsonl')
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('CONDITIONED_ANALYSIS_COMPLETE', len(per_dev), flush=True)


if __name__ == '__main__':
    main()
