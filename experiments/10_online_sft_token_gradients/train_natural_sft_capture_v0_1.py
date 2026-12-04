#!/usr/bin/env python3
"""Run ordinary SFT using the existing exact online token-gradient recorder.

The inherited recorder expects four rows per scheduling bundle. Here each row
has a different context group: a bundle is *not* a matched material, and two
bundles give two independent examples per operation at the same model state.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_sft_online_gradients_v0_1.json'
CORE_PATH = ROOT / 'experiments/10_online_sft_token_gradients/train_and_capture.py'


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode('utf8')).hexdigest()


def load_unmatched_bundles(cfg):
    data = ROOT / cfg['data_directory']
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest.get('status') != cfg['data_manifest_status']:
        raise ValueError('unexpected data status')
    entry = manifest['selection']['candidate_train']
    path = data / entry['file']
    if sha_file(path) != entry['sha256']:
        raise ValueError('training file hash mismatch')
    rows = defaultdict(list)
    groups = set()
    sample_ids = set()
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            op = row['operation']
            if row['split'] != 'candidate_train' or op not in cfg['operations']:
                raise ValueError('unexpected split or operation')
            if row['context_group'] in groups or row['sample_id'] in sample_ids:
                raise ValueError('repeated context group or sample')
            groups.add(row['context_group'])
            sample_ids.add(row['sample_id'])
            enc = row['tokenized']
            if not 0 < enc['prompt_length'] < len(enc['input_ids']):
                raise ValueError('empty prompt or target')
            row['pair_id'] = row['context_group']
            row['group_keys'] = [row['context_group']]
            row['language'] = 'unverified_source_field:' + str(row['source_language_field'])
            rows[op].append(row)
    if len(sample_ids) != entry['rows'] or {k: len(v) for k, v in rows.items()} != entry['operations']:
        raise ValueError('sample count mismatch')
    counts = {op: len(rows[op]) for op in cfg['operations']}
    if len(set(counts.values())) != 1 or next(iter(counts.values())) % cfg['groups_per_batch']:
        raise ValueError('functional sample counts must be equal and divisible by groups_per_batch')
    for op in cfg['operations']:
        rows[op].sort(key=lambda r: stable(cfg['selection_seed'], op, r['sample_id']))
    bundles = []
    for i in range(next(iter(counts.values()))):
        bundle = [rows[op][i] for op in cfg['operations']]
        bundles.append(('natural_helpsteer3', 'scheduling_bundle_' + str(i), bundle))
    return bundles, {'manifest_sha256': sha_file(manifest_path), 'file_sha256': {path.name: sha_file(path)},
                     'bundle_semantics': 'independent context groups, one per function; not a material-matched pair',
                     'context_groups': len(groups), 'operations': counts, 'wrapper_sha256': sha_file(Path(__file__))}


def main():
    spec = importlib.util.spec_from_file_location('original_sft_capture', CORE_PATH)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.CONFIG = CONFIG
    core.load_groups = load_unmatched_bundles
    core.main()


if __name__ == '__main__':
    main()
