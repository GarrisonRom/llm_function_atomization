#!/usr/bin/env python3
"""Freeze candidate training and development views for the matched study.

The existing fixed-checkpoint observation data define the 2,500 groups used
for exploratory training. No final-test split is accessed. For the three known
confounded task families, independently balance the target Judge and Choose
factors within source/language strata by choosing one of the already-built
original or counterbalanced views. Retain both views for development.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_gradient_observation_v1_1'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/data'
SEED = 'matched-training-view-2026-11-18-v1'
OPS = ('produce', 'judge', 'choose', 'change')
FACTORS = {'judge': ('valid', 'invalid'), 'choose': ('A', 'B')}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(*items):
    return hashlib.sha256('|'.join((SEED, *items)).encode('utf8')).digest()


def rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError('data row is not an object')
            yield value


def write_gzip(path, records):
    with path.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as zipped:
            for row in records:
                zipped.write((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8'))


def main():
    if DEST.exists() or DEST.with_name(DEST.name + '.partial').exists():
        raise FileExistsError(DEST)
    original_dir, alt_dir = BASE / 'data', BASE / 'counterbalanced_observation_v1_1/data'
    om_path, am_path = original_dir / 'manifest.json', alt_dir / 'manifest.json'
    original_manifest = json.loads(om_path.read_text(encoding='utf8'))
    alt_manifest = json.loads(am_path.read_text(encoding='utf8'))
    if original_manifest.get('status') != 'complete_candidate_labels_unreviewed':
        raise ValueError('original candidate preparation is not complete')
    if alt_manifest.get('status') != 'complete_candidate_alternatives_unreviewed':
        raise ValueError('counterbalanced candidate preparation is not complete')
    partial = DEST.with_name(DEST.name + '.partial')
    split_rows, alt_by_split, source_hashes = {}, {}, {}
    for split in ('candidate_train', 'candidate_validation'):
        originals = original_dir / original_manifest['files'][split]['path']
        alternatives = alt_dir / alt_manifest['files'][split]['path']
        for path, meta in ((originals, original_manifest['files'][split]),
                           (alternatives, alt_manifest['files'][split])):
            if sha(path) != meta['sha256']:
                raise ValueError('candidate file digest mismatch: ' + str(path))
            source_hashes[str(path.relative_to(ROOT))] = meta['sha256']
        o, a = list(rows(originals)), list(rows(alternatives))
        if len(o) != (10000 if split == 'candidate_train' else 2000):
            raise ValueError('unexpected original count')
        if len(a) != (3000 if split == 'candidate_train' else 600):
            raise ValueError('unexpected alternative count')
        if any(r['split'] != split for r in o + a):
            raise ValueError('wrong split')
        if len({r['sample_id'] for r in o + a}) != len(o) + len(a):
            raise ValueError('duplicate sample ID')
        by_original = {r['original_sample_id']: r for r in a}
        if len(by_original) != len(a):
            raise ValueError('duplicate alternative parent')
        originals_by_id = {r['sample_id']: r for r in o}
        for old_id, alt in by_original.items():
            if old_id not in originals_by_id:
                raise ValueError('alternative has no original')
            orig = originals_by_id[old_id]
            if any(orig[k] != alt[k] for k in ('pair_id', 'split', 'task_family', 'operation',
                                                'source_dataset', 'language', 'group_keys', 'material_sha256')):
                raise ValueError('alternative provenance mismatch')
            if orig['operation'] not in FACTORS or {alt['intervention_value'], alt['original_intervention_value']} != set(FACTORS[orig['operation']]):
                raise ValueError('alternative does not reverse intended factor')
        split_rows[split], alt_by_split[split] = o, by_original
    for field in ('pair_id', 'material_sha256'):
        left = {r[field] for r in split_rows['candidate_train']}
        right = {r[field] for r in split_rows['candidate_validation']}
        if left & right:
            raise ValueError('known train/development overlap: ' + field)
    keys = lambda r: {json.dumps(x, ensure_ascii=False, sort_keys=True) for x in r['group_keys']}
    train_keys = set().union(*(keys(r) for r in split_rows['candidate_train']))
    dev_keys = set().union(*(keys(r) for r in split_rows['candidate_validation']))
    if train_keys & dev_keys:
        raise ValueError('known source-group train/development overlap')

    training = split_rows['candidate_train']
    alt_index = alt_by_split['candidate_train']
    strata = defaultdict(list)
    for row in training:
        if row['sample_id'] in alt_index:
            key = (row['task_family'], row['source_dataset'], row['language'], row['operation'])
            strata[key].append(row)
    chosen = {}
    balance = Counter()
    for key, group in sorted(strata.items()):
        op = key[-1]
        ordered = sorted(group, key=lambda r: rank(op, r['pair_id']))
        for i, orig in enumerate(ordered):
            # The two operations have independent hash orderings and parity;
            # group size is balanced to within one within each source stratum.
            value = FACTORS[op][i % 2]
            alt = alt_index[orig['sample_id']]
            row = orig if alt['original_intervention_value'] == value else alt
            chosen[orig['sample_id']] = row
            balance[(*key, value)] += 1
    selected = [chosen.get(row['sample_id'], row) for row in training]
    dev = split_rows['candidate_validation'] + list(alt_by_split['candidate_validation'].values())
    if len(chosen) != 3000 or len(selected) != 10000 or len(dev) != 2600:
        raise ValueError('unexpected frozen view counts')
    if len({r['sample_id'] for r in selected}) != len(selected) or len({r['sample_id'] for r in dev}) != len(dev):
        raise ValueError('duplicate selected sample ID')

    role_coverage, counts, token_counts = Counter(), Counter(), Counter()
    for row in selected:
        tok = row['tokenized']
        if len(tok['input_ids']) - tok['prompt_length'] != len(tok['target_roles']) or not tok['target_roles']:
            raise ValueError('invalid stored target token alignment')
        key = (row['operation'], row['task_family'], row['source_dataset'], row['language'])
        counts[key] += 1
        token_counts[key] += len(tok['target_roles'])
        for role in set(tok['target_roles']):
            role_coverage[(*key, role)] += 1
    partial.mkdir(parents=True)
    files = {}
    for op in OPS:
        subset = sorted((r for r in selected if r['operation'] == op), key=lambda r: rank(op, r['sample_id']))
        if len(subset) != 2500:
            raise ValueError('unexpected per-operation training count')
        path = partial / ('train_' + op + '.jsonl.gz')
        write_gzip(path, subset)
        files[path.name] = {'sha256': sha(path), 'rows': len(subset)}
    dev_path = partial / 'development_both_views.jsonl.gz'
    write_gzip(dev_path, sorted(dev, key=lambda r: rank('development', r['sample_id'])))
    files[dev_path.name] = {'sha256': sha(dev_path), 'rows': len(dev)}
    def flat(counter):
        return [{'keys': list(k), 'count': v} for k, v in sorted(counter.items())]
    report = {'status': 'complete_candidate_labels_unreviewed', 'seed': SEED,
              'prepare_script_sha256': sha(Path(__file__)), 'source_manifest_sha256': sha(om_path),
              'alternative_manifest_sha256': sha(am_path), 'source_files': source_hashes,
              'train_samples': len(selected), 'train_material_groups': len({r['pair_id'] for r in selected}),
              'development_samples': len(dev), 'development_material_groups': len({r['pair_id'] for r in dev}),
              'known_pair_material_and_group_overlap': 0,
              'chosen_alternatives': sum(r['sample_id'] != old for old, r in chosen.items()),
              'factor_balance': flat(balance), 'train_samples_by_stratum': flat(counts),
              'train_target_tokens_by_stratum': flat(token_counts), 'train_role_coverage': flat(role_coverage),
              'files': files, 'limitations': [
                  'This is a 2,500-material exploratory subset, not the whole project corpus.',
                  'Instructions and candidate labels remain partly templated and unreviewed.',
                  'Counterbalanced views change candidate inputs and targets together.',
                  'Development includes both paired views and must be analyzed by source/material group.',
                  'No held-out final-test data were read.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, DEST)
    print('MATCHED_TRAINING_DATA_PREPARED', json.dumps({'train_samples': len(selected), 'development_samples': len(dev),
          'chosen_alternatives': report['chosen_alternatives'], 'output': str(DEST)}), flush=True)


if __name__ == '__main__':
    main()
