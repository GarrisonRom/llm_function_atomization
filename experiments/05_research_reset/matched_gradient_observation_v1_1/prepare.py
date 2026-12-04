#!/usr/bin/env python3
"""Select and tokenize matched train/dev groups for fixed-checkpoint diagnostics."""
from __future__ import annotations

from bisect import bisect_right
import collections
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
for dep in (ROOT / '.deps/pyarrow',):
    if dep.exists():
        sys.path.insert(0, str(dep))
import pyarrow.parquet as pq
from transformers import AutoTokenizer

CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
SPLITS = ('candidate_train', 'candidate_validation')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def rank(seed, *parts):
    return hashlib.sha256('|'.join((seed, *map(str, parts))).encode('utf8')).digest()


def role_for(offset, spans, starts):
    start, end = offset
    if start >= end:
        return 'unknown'
    idx = bisect_right(starts, start) - 1
    if idx < 0:
        return 'unknown'
    item = spans[idx]
    if start >= item['start'] and end <= item['end']:
        return item['role']
    return 'boundary'


def encode_group(records, tokenizer, cfg):
    encoded = []
    for row in records:
        prompt, target = row['prompt'], row['target']
        if not prompt or not target:
            return None, 'empty_prompt_or_target'
        chat = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = chat.find(prompt)
        if at < 0 or chat.find(prompt, at + 1) >= 0:
            return None, 'chat_prompt_not_unique'
        ip = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
        ot = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
        prompt_ids, target_ids = ip['input_ids'], ot['input_ids']
        if not target_ids:
            return None, 'empty_target_tokens'
        response_ids = target_ids + [tokenizer.eos_token_id]
        if len(prompt_ids) > cfg['max_prompt_tokens']:
            return None, 'prompt_token_limit'
        if len(response_ids) > cfg['max_target_tokens_including_eos']:
            return None, 'target_token_limit'
        if len(prompt_ids) + len(response_ids) > cfg['max_total_tokens']:
            return None, 'total_token_limit'
        input_spans = row['input_spans']
        output_spans = row['output_spans']
        istarts = [span['start'] for span in input_spans]
        ostarts = [span['start'] for span in output_spans]
        input_roles = []
        for start, end in ip['offset_mapping']:
            if start == end or end <= at or start >= at + len(prompt):
                input_roles.append('chat_control')
            elif start < at or end > at + len(prompt):
                input_roles.append('boundary')
            else:
                input_roles.append(role_for((start - at, end - at), input_spans, istarts))
        target_roles = [role_for(offset, output_spans, ostarts) for offset in ot['offset_mapping']] + ['eos']
        if len(input_roles) != len(prompt_ids) or len(target_roles) != len(response_ids):
            raise ValueError('token/role count mismatch ' + row['sample_id'])
        item = {key: row[key] for key in (
            'sample_id', 'pair_id', 'parent_sample_id', 'split', 'operation', 'task_family',
            'task_variant', 'instruction_variant', 'language', 'instruction_language', 'domain',
            'source_dataset', 'source_license', 'source_rights_review', 'group_keys', 'material_sha256',
            'prompt', 'target', 'input_spans', 'output_spans', 'verifier_json', 'reference_json')}
        item['tokenized'] = {'input_ids': prompt_ids + response_ids, 'prompt_length': len(prompt_ids),
                             'input_roles': input_roles, 'target_roles': target_roles}
        encoded.append(item)
    return encoded, None


def main():
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    dataset = ROOT / cfg['dataset_directory']
    manifest_path = dataset / 'manifest.json'
    if digest(manifest_path) != cfg['dataset_manifest_sha256']:
        raise ValueError('dataset manifest mismatch')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    previous = ROOT / cfg['previous_training_data']
    if digest(previous) != cfg['previous_training_data_sha256']:
        raise ValueError('checkpoint prior training data mismatch')
    old_groups, old_ids = set(), set()
    with previous.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            old_groups.update(row.get('group_keys') or [])
            old_ids.add(row['sample_id'])
    model_path = ROOT / cfg['model']
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError('fast tokenizer with EOS required')
    tokenizer_hashes = {name: digest(model_path / name) for name in
                        ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
                        if (model_path / name).is_file()}
    destination = ROOT / cfg['output_directory'] / 'data'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()

    exclusions = collections.Counter()
    selected_all = {}
    selected_groups, selected_materials = set(), set()
    family_counts, stratum_counts = collections.Counter(), collections.Counter()
    token_role_counts = collections.Counter()
    output_paths = {}
    checkpoint_file = ROOT / cfg['checkpoint_adapter'] / 'adapter_model.safetensors'
    if not checkpoint_file.is_file():
        raise FileNotFoundError(checkpoint_file)

    for split in SPLITS:
        pools = collections.defaultdict(list)
        for op in OPS:
            rel = f'{split}/{op}.parquet'
            if digest(dataset / rel) != manifest['files'][rel]['sha256']:
                raise ValueError('input checksum mismatch ' + rel)
        parquet = pq.ParquetFile(dataset / split / 'produce.parquet')
        columns = ['pair_id', 'parent_sample_id', 'task_family', 'language', 'source_dataset',
                   'group_keys', 'material_sha256']
        for batch in parquet.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                fam = row['task_family']
                if fam not in cfg['families']:
                    continue
                groups = row['group_keys'] or []
                if not groups:
                    exclusions[(split, fam, 'missing_group_keys')] += 1
                    continue
                if cfg['exclude_known_checkpoint_training_groups'] and (
                        set(groups) & old_groups or row['parent_sample_id'] in old_ids):
                    exclusions[(split, fam, 'known_checkpoint_training_overlap')] += 1
                    continue
                key = (fam, row['source_dataset'], row['language'])
                pools[key].append(row)
        for key, pool in pools.items():
            pool.sort(key=lambda x: rank(cfg['selection_seed'], split, *key, x['pair_id']))

        reserve, reserved_groups, reserved_materials = {}, set(selected_groups), set(selected_materials)
        for family in cfg['families']:
            keys = sorted(key for key in pools if key[0] == family)
            indices = {key: 0 for key in keys}
            desired = cfg['groups_per_family'][split] * cfg['candidate_multiplier']
            available, reserved_count = True, 0
            while reserved_count < desired and available:
                available = False
                for key in keys:
                    pool = pools[key]
                    while indices[key] < len(pool):
                        row = pool[indices[key]]
                        indices[key] += 1
                        groups = set(row['group_keys'])
                        if groups & reserved_groups or row['material_sha256'] in reserved_materials:
                            exclusions[(split, family, 'reserved_duplicate_group_or_material')] += 1
                            continue
                        available = True
                        reserve[row['pair_id']] = row
                        reserved_groups.update(groups)
                        reserved_materials.add(row['material_sha256'])
                        reserved_count += 1
                        break
                    if reserved_count >= desired:
                        break
        print('RESERVED', split, len(reserve), flush=True)
        retrieved = {pair: {} for pair in reserve}
        for op in OPS:
            parquet = pq.ParquetFile(dataset / split / f'{op}.parquet')
            for batch in parquet.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    if row['pair_id'] in retrieved:
                        pair = row['pair_id']
                        if op in retrieved[pair] or row['operation'] != op or row['split'] != split:
                            raise ValueError('duplicate or mispartitioned operation ' + pair)
                        retrieved[pair][op] = row
            print('LOADED', split, op, len(retrieved), flush=True)
        output = partial / (split + '.jsonl.gz')
        output_paths[split] = output
        with output.open('xb') as binary, gzip.GzipFile(fileobj=binary, mode='wb', compresslevel=4, mtime=0, filename='') as zipped, \
             io.TextIOWrapper(zipped, encoding='utf8', newline='\n') as out:
            for family in cfg['families']:
                target = cfg['groups_per_family'][split]
                for pair, metadata in reserve.items():
                    if metadata['task_family'] != family or family_counts[(split, family)] >= target:
                        continue
                    by_op = retrieved[pair]
                    if set(by_op) != set(OPS):
                        raise ValueError('incomplete four-operation group ' + pair)
                    rows = [by_op[op] for op in OPS]
                    if any(row['group_keys'] != metadata['group_keys'] or
                           row['material_sha256'] != metadata['material_sha256'] or
                           row['parent_sample_id'] != metadata['parent_sample_id'] for row in rows):
                        raise ValueError('pair provenance mismatch ' + pair)
                    encoded, reason = encode_group(rows, tokenizer, cfg)
                    if reason:
                        exclusions[(split, family, reason)] += 1
                        continue
                    if set(metadata['group_keys']) & selected_groups or metadata['material_sha256'] in selected_materials:
                        raise ValueError('selected group or material reused ' + pair)
                    selected_groups.update(metadata['group_keys'])
                    selected_materials.add(metadata['material_sha256'])
                    selected_all[pair] = split
                    family_counts[(split, family)] += 1
                    stratum_counts[(split, family, metadata['source_dataset'], metadata['language'])] += 1
                    for row in encoded:
                        for role in row['tokenized']['target_roles']:
                            token_role_counts[(split, row['operation'], 'output', role)] += 1
                        for role in row['tokenized']['input_roles']:
                            token_role_counts[(split, row['operation'], 'input', role)] += 1
                        out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
                if family_counts[(split, family)] != target:
                    raise ValueError(f'insufficient eligible groups: {split}/{family} {family_counts[(split, family)]}/{target}')
                print('SELECTED', split, family, family_counts[(split, family)], flush=True)
        del retrieved, reserve, pools

    def flat(counter):
        return [{'keys': list(key), 'count': count} for key, count in sorted(counter.items())]
    result = {
        'status': 'complete_candidate_labels_unreviewed',
        'config_sha256': digest(CONFIG), 'script_sha256': digest(Path(__file__)),
        'dataset_manifest_sha256': digest(manifest_path),
        'checkpoint_adapter_sha256': digest(checkpoint_file),
        'previous_training_sha256': digest(previous), 'tokenizer_file_sha256': tokenizer_hashes,
        'rows': len(selected_all) * len(OPS), 'groups': len(selected_all),
        'groups_by_split_family': flat(family_counts), 'groups_by_split_family_source_language': flat(stratum_counts),
        'excluded_records': flat(exclusions), 'token_role_counts': flat(token_role_counts),
        'train_validation_known_group_intersection': 0, 'selected_known_checkpoint_training_group_intersection': 0,
        'files': {split: {'path': path.name, 'sha256': digest(path)} for split, path in output_paths.items()},
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': ['Prior checkpoint may have other unrecorded exposure and pretraining exposure.',
                        'Per-family and source-language balanced sampling is not representative of the source corpus.',
                        'Automatic spans are unreviewed; boundary and unknown tokens are tracked separately.',
                        'Tasks retain format, source and label confounds; final test is not read.'],
    }
    (partial / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('PREPARATION_COMPLETE', json.dumps({'groups': result['groups'], 'rows': result['rows'],
                                              'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
