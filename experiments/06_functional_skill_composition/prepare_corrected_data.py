#!/usr/bin/env python3
"""Freeze a provenance-preserving correction of one ambiguous Judge directive."""
from __future__ import annotations

from collections import Counter
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
OLD = '核对建议的替换字符串是否与指定字符串完全相同。'
NEW = '核对建议替换值（Proposed）是否与指定替换值（Replacement）完全相同。'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError('candidate row is not an object')
            yield value


def write_gzip(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as out:
            for row in rows:
                out.write((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8'))


def load_encoder():
    path = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/prepare.py'
    spec = importlib.util.spec_from_file_location('original_matched_prepare', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def correct(row, tokenizer, encoder, limits):
    if row['operation'] != 'judge' or row['task_family'] != 'chinese_counterfactual_edit':
        return row, None
    verifier = json.loads(row['verifier_json'])
    target = json.loads(row['target'])
    expected = 'match' if verifier['proposed'] == verifier['replacement'] else 'mismatch'
    if verifier.get('expected_verdict') != expected or target.get('verdict') != expected or target.get('reference') != verifier['replacement']:
        raise ValueError('Chinese Judge reference disagrees with explicit comparison: ' + row['sample_id'])
    prompt = row['prompt']
    if OLD not in prompt:
        return row, None
    if prompt.count(OLD) != 1:
        raise ValueError('ambiguous directive occurs more than once: ' + row['sample_id'])
    start = prompt.index(OLD)
    end = start + len(OLD)
    delta = len(NEW) - len(OLD)
    revised = copy.deepcopy(row)
    revised['prompt'] = prompt[:start] + NEW + prompt[end:]
    touched = 0
    for span in revised['input_spans']:
        a, b = span['start'], span['end']
        if a <= start and end <= b:
            if span['field'] != 'prompt' or span['role'] != 'task_instruction':
                raise ValueError('edit is not inside the task directive')
            span['end'] += delta
            touched += 1
        elif a >= end:
            span['start'] += delta
            span['end'] += delta
        elif b > start:
            raise ValueError('edit overlaps a span boundary')
    if touched != 1:
        raise ValueError('expected exactly one edited directive span')
    encoded, reason = encoder.encode_group([revised], tokenizer, limits)
    if reason or len(encoded) != 1:
        raise ValueError('corrected item cannot be tokenized: ' + str(reason))
    before, after = row['tokenized'], encoded[0]['tokenized']
    if (before['input_ids'][before['prompt_length']:] != after['input_ids'][after['prompt_length']:]
            or before['target_roles'] != after['target_roles']):
        raise ValueError('correction changed target tokens or target roles')
    revised['tokenized'] = after
    return revised, {'sample_id': row['sample_id'], 'pair_id': row['pair_id'],
                     'original_prompt_sha256': hashlib.sha256(prompt.encode('utf8')).hexdigest(),
                     'corrected_prompt_sha256': hashlib.sha256(revised['prompt'].encode('utf8')).hexdigest()}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    src = ROOT / cfg['source_data_directory']
    dst = ROOT / cfg['data_directory']
    partial = dst.with_name(dst.name + '.partial')
    if dst.exists() or partial.exists():
        raise FileExistsError(dst)
    source_manifest_path = src / 'manifest.json'
    source_manifest = json.loads(source_manifest_path.read_text(encoding='utf8'))
    if source_manifest['status'] != 'complete_candidate_labels_unreviewed':
        raise ValueError('original dataset is not in the expected candidate state')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('offset-aware fast tokenizer required')
    encoder = load_encoder()
    limits = json.loads((ROOT / 'configs/training/matched_gradient_observation_v1_1.json').read_text(encoding='utf8'))
    partial.mkdir(parents=True)
    files, corrections, stats = {}, [], Counter()
    names = [f'train_{op}.jsonl.gz' for op in cfg['operations']] + ['development_both_views.jsonl.gz']
    for name in names:
        path = src / name
        if sha(path) != source_manifest['files'][name]['sha256']:
            raise ValueError('source digest mismatch: ' + name)
        original = list(records(path))
        expected_count = 2600 if name.startswith('development') else 2500
        expected_split = 'candidate_validation' if name.startswith('development') else 'candidate_train'
        if len(original) != expected_count or len({r['sample_id'] for r in original}) != expected_count:
            raise ValueError('unexpected count or duplicate in ' + name)
        if any(r['split'] != expected_split for r in original):
            raise ValueError('unexpected split in ' + name)
        revised = []
        file_changes = []
        for row in original:
            value, change = correct(row, tokenizer, encoder, limits)
            revised.append(value)
            if change is not None:
                file_changes.append(change)
                corrections.append({'file': name, **change})
        if file_changes:
            write_gzip(partial / name, revised)
        else:
            shutil.copyfile(path, partial / name)
        stats[name] = len(file_changes)
        files[name] = {'sha256': sha(partial / name), 'rows': len(revised), 'source_sha256': sha(path)}
        print('PREPARED', name, 'rows', len(revised), 'corrected', len(file_changes), flush=True)
    if stats['train_judge.jsonl.gz'] != 253 or stats['development_both_views.jsonl.gz'] != 90 or sum(stats.values()) != 343:
        raise ValueError('unexpected correction counts: ' + repr(dict(stats)))
    with (partial / 'corrections.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in corrections:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'status': 'complete_candidate_labels_unreviewed', 'source_manifest_sha256': sha(source_manifest_path),
              'config_sha256': sha(CONFIG), 'preparation_script_sha256': sha(Path(__file__)),
              'encoder_script_sha256': sha(Path(encoder.__file__)), 'old_directive': OLD, 'new_directive': NEW,
              'files': files, 'corrections': dict(stats), 'corrections_sha256': sha(partial / 'corrections.jsonl'),
              'notes': ['Unchanged files are byte-identical copies.',
                        'Sample IDs are retained to pair prior data; this manifest identifies the corrected revision.',
                        'Source labels, natural-language reasoning and task diversity still need independent review.',
                        'No final-test data are used.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dst)
    print('CORRECTED_DATA_COMPLETE', json.dumps(dict(stats), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
