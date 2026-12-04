#!/usr/bin/env python3
"""Prepare fixed per-example cluster weights and stratified shuffle controls."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import math
import os
import random

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def length_bin(n):
    return '01-08' if n <= 8 else '09-32' if n <= 32 else '33-128' if n <= 128 else '129+'


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['data_directory']
    manifest_path = base / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['status'] != cfg['data_manifest_status']:
        raise ValueError('unexpected data manifest status')
    cluster_dir = ROOT / cfg['cluster_directory']
    summary = json.loads((cluster_dir / 'summary.json').read_text(encoding='utf8'))
    if (summary['status'] != 'complete_exploratory' or summary['checkpoint'] != 'base_initial_lora'
            or summary['train_samples'] != 10000):
        raise ValueError('unexpected cluster results')
    assignment_path = cluster_dir / f"assignments_k{cfg['cluster_k']}.jsonl"
    assignments = {}
    with assignment_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_train':
                continue
            if row['sample_id'] in assignments:
                raise ValueError('duplicate cluster sample')
            assignments[row['sample_id']] = row
    rows = []
    source_hashes = {}
    for op in cfg['operations']:
        source = base / f'train_{op}.jsonl.gz'
        source_hashes[op] = sha(source)
        if source_hashes[op] != manifest['files'][source.name]['sha256']:
            raise ValueError('training file hash mismatch: ' + op)
        seen = 0
        with gzip.open(source, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                sample = row['sample_id']
                if row['operation'] != op or row['split'] != 'candidate_train' or sample not in assignments:
                    raise ValueError('unmatched training row: ' + sample)
                a = assignments[sample]
                for key in ('pair_id', 'operation', 'task_family', 'source_dataset', 'language'):
                    if row[key] != a[key]:
                        raise ValueError('assignment metadata mismatch: ' + sample + ' ' + key)
                count = len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length']
                if count != a['target_tokens_including_eos'] or count <= 0:
                    raise ValueError('target length mismatch: ' + sample)
                rows.append({'sample_id': sample, 'pair_id': row['pair_id'], 'operation': op,
                             'task_family': row['task_family'], 'source_dataset': row['source_dataset'],
                             'language': row['language'], 'target_length_bin': length_bin(count),
                             'target_tokens_including_eos': count, 'cluster': a['cluster'],
                             'cluster_cosine_to_center': a['cosine_to_center']})
                seen += 1
        if seen != cfg['train_samples_per_operation']:
            raise ValueError('unexpected number of samples for ' + op)
    if len({r['sample_id'] for r in rows}) != len(rows) or len(rows) != len(assignments):
        raise ValueError('training/assignment sample sets differ')
    diagnostics = {}
    for op in cfg['operations']:
        selected = [r for r in rows if r['operation'] == op]
        counts = Counter(r['cluster'] for r in selected)
        raw = [counts[r['cluster']] ** (-cfg['weight_exponent']) for r in selected]
        raw_mean = sum(raw) / len(raw)
        clipped = [max(cfg['weight_clip'][0], min(cfg['weight_clip'][1], x / raw_mean)) for x in raw]
        normalization = sum(clipped) / len(clipped)
        for row, value in zip(selected, clipped, strict=True):
            row['weight_ordinary'] = 1.0
            row['weight_cluster_weighted'] = value / normalization
        bins = defaultdict(list)
        for row in selected:
            bins[tuple(row[key] for key in cfg['strata'])].append(row)
        for key, items in sorted(bins.items()):
            values = [r['weight_cluster_weighted'] for r in items]
            seed = int(sha256((str(cfg['shuffle_seed']) + '|' + json.dumps(key, ensure_ascii=False)).encode()).hexdigest()[:16], 16)
            random.Random(seed).shuffle(values)
            for row, value in zip(items, values, strict=True):
                row['weight_stratified_shuffle'] = value
        changed = sum(not math.isclose(r['weight_cluster_weighted'], r['weight_stratified_shuffle'], rel_tol=1e-12)
                      for r in selected)
        diagnostics[op] = {'samples': len(selected), 'cluster_counts': dict(sorted(counts.items())),
                           'cluster_weights': {str(c): next(r['weight_cluster_weighted'] for r in selected if r['cluster'] == c)
                                               for c in sorted(counts)},
                           'weight_mean': sum(r['weight_cluster_weighted'] for r in selected) / len(selected),
                           'shuffle_changed_samples': changed, 'shuffle_changed_fraction': changed / len(selected),
                           'strata': len(bins), 'singleton_strata': sum(len(items) == 1 for items in bins.values())}
    dest = ROOT / cfg['run_directory'] / 'plan'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    with (partial / 'weights.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row in sorted(rows, key=lambda r: r['sample_id']):
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    result = {'status': 'complete', 'training_samples': len(rows), 'operations': diagnostics,
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'data_manifest_sha256': sha(manifest_path), 'data_sha256_by_operation': source_hashes,
              'cluster_summary_sha256': sha(cluster_dir / 'summary.json'),
              'cluster_assignments_sha256': sha(assignment_path),
              'initial_adapter_weights_sha256': sha(ROOT / cfg['initial_adapter'] / 'adapter_model.safetensors'),
              'weights_sha256': sha(partial / 'weights.jsonl'), 'limitations': cfg['limitations']}
    (partial / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CLUSTER_GUIDED_PLAN_COMPLETE', json.dumps(diagnostics, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
