#!/usr/bin/env python3
"""Prepare all counterbalanced alternatives for the frozen matched-gradient sample."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
for dep in (ROOT / '.deps/pyarrow', Path(__file__).parent):
    if dep.exists():
        sys.path.insert(0, str(dep))
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import prepare

CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
CONTROLS = ROOT / 'data/processed/function_gradient_matched/counterbalanced_controls_v1.1'
CONTROL_AUDIT = ROOT / 'outputs/data_audits/function_gradient_counterbalanced_controls_v1_1/audit.json'
FAMILIES = ('reading_qa_exact_control', 'synthetic_python_repair', 'chinese_counterfactual_edit')
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('judge', 'choose')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    original_data = base / 'data'
    original_manifest_path = original_data / 'manifest.json'
    original_manifest = json.loads(original_manifest_path.read_text(encoding='utf8'))
    controls_manifest_path = CONTROLS / 'manifest.json'
    controls = json.loads(controls_manifest_path.read_text(encoding='utf8'))
    audit = json.loads(CONTROL_AUDIT.read_text(encoding='utf8'))
    if (original_manifest['config_sha256'] != sha(CONFIG)
            or controls['status'] != 'complete_rule_checked_candidates_unreviewed'
            or audit['status'] != 'complete_rule_checked_automatic_labels_unreviewed'
            or audit['control_manifest_sha256'] != sha(controls_manifest_path)):
        raise ValueError('source configuration or control audit mismatch')
    destination = base / 'counterbalanced_observation_v1_1/data'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    model_path = ROOT / cfg['model']
    for name, expected in original_manifest['tokenizer_file_sha256'].items():
        if sha(model_path / name) != expected:
            raise ValueError('tokenizer hash mismatch: ' + name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError('fast tokenizer with EOS required')
    partial.mkdir(parents=True)
    totals, rejected, files = Counter(), Counter(), {}
    selected_pairs = set()
    for split in SPLITS:
        info = original_manifest['files'][split]
        original_path = original_data / info['path']
        if sha(original_path) != info['sha256']:
            raise ValueError('original prepared data hash mismatch')
        selected = {}
        with gzip.open(original_path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['task_family'] not in FAMILIES or row['operation'] not in OPS:
                    continue
                pair = row['pair_id']
                if row['split'] != split or row['operation'] in selected.setdefault(pair, {}):
                    raise ValueError('duplicate or mispartitioned original view')
                selected[pair][row['operation']] = row
        expected = len(FAMILIES) * cfg['groups_per_family'][split]
        if len(selected) != expected or any(set(value) != set(OPS) for value in selected.values()):
            raise ValueError('original paired subset incomplete')
        if selected_pairs.intersection(selected):
            raise ValueError('pair ID across original splits')
        selected_pairs.update(selected)
        found = {pair: {op: [] for op in OPS} for pair in selected}
        for op in OPS:
            rel = f'{split}/{op}.parquet'
            path = CONTROLS / rel
            if sha(path) != controls['files'][rel]['sha256']:
                raise ValueError('control file hash mismatch: ' + rel)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    if row['pair_id'] in found:
                        if row['operation'] != op or row['split'] != split:
                            raise ValueError('invalid control partition')
                        found[row['pair_id']][op].append(row)
        out_path = partial / (split + '.jsonl.gz')
        with out_path.open('xb') as binary, gzip.GzipFile(fileobj=binary, mode='wb', compresslevel=4, mtime=0, filename='') as zipped, \
             io.TextIOWrapper(zipped, encoding='utf8', newline='\n') as out:
            for pair, originals in selected.items():
                alternatives = []
                for op in OPS:
                    source = originals[op]
                    candidates = found[pair][op]
                    if len(candidates) != 2:
                        raise ValueError('missing control alternatives: ' + pair)
                    for candidate in candidates:
                        for key in ('pair_id', 'split', 'task_family', 'group_keys', 'material_sha256',
                                    'source_dataset', 'language'):
                            if candidate[key] != source[key]:
                                raise ValueError('control provenance mismatch: ' + key)
                        if candidate['parent_matched_sample_id'] != source['sample_id']:
                            raise ValueError('original sample identity mismatch')
                    same = [row for row in candidates if row['prompt'] == source['prompt'] and row['target'] == source['target']]
                    other = [row for row in candidates if not (row['prompt'] == source['prompt'] and row['target'] == source['target'])]
                    if len(same) != 1 or len(other) != 1:
                        raise ValueError('original view not uniquely matched: ' + pair)
                    encoded, reason = prepare.encode_group(other, tokenizer, cfg)
                    if reason:
                        rejected[(split, source['task_family'], op, reason)] += 1
                        alternatives = []
                        break
                    item = encoded[0]
                    item.update({'original_sample_id': source['sample_id'],
                                 'original_intervention_value': same[0]['intervention_value'],
                                 'intervention_factor': other[0]['intervention_factor'],
                                 'intervention_value': other[0]['intervention_value']})
                    alternatives.append(item)
                if not alternatives:
                    continue
                if tuple(row['operation'] for row in alternatives) != OPS:
                    raise ValueError('incomplete alternate pair')
                family = originals['judge']['task_family']
                totals[(split, family, 'groups')] += 1
                for row in alternatives:
                    totals[(split, family, row['operation'], row['intervention_value'])] += 1
                    out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        files[split] = {'path': out_path.name, 'sha256': sha(out_path)}
        print('COUNTERBALANCED_PREPARED', split, sum(value for key, value in totals.items()
              if len(key) == 3 and key[0] == split and key[2] == 'groups'), flush=True)
    groups = sum(value for key, value in totals.items() if len(key) == 3 and key[2] == 'groups')
    report = {'status': 'complete_candidate_alternatives_unreviewed', 'groups': groups, 'rows': groups * 2,
              'original_prepared_manifest_sha256': sha(original_manifest_path), 'config_sha256': sha(CONFIG),
              'controls_manifest_sha256': sha(controls_manifest_path), 'control_audit_sha256': sha(CONTROL_AUDIT),
              'prepare_script_sha256': sha(Path(__file__)), 'tokenizer_file_sha256': original_manifest['tokenizer_file_sha256'],
              'counts': [{'keys': list(key), 'count': value} for key, value in sorted(totals.items())],
              'rejected': [{'keys': list(key), 'count': value} for key, value in sorted(rejected.items())],
              'files': files, 'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Alternative views share original material groups and are not independent examples.',
                              'Automatic reference labels and character roles remain unreviewed.',
                              'Original checkpoint exposure and other prompt/format confounds are not eliminated.',
                              'No gradient calculation or final-test access occurred in preparation.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('COUNTERBALANCED_PREPARATION_COMPLETE', groups, groups * 2, flush=True)


if __name__ == '__main__':
    main()
