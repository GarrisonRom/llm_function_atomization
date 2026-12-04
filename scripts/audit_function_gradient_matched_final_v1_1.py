#!/usr/bin/env python3
"""Audit held-out request/reference separation without reading answer columns."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.deps/pyarrow').exists():
    sys.path.insert(0, str(ROOT / '.deps/pyarrow'))
import pyarrow.parquet as pq
import build_function_gradient_matched_final_v1_1 as builder

DATASET = ROOT / 'data/processed/function_gradient_matched/v1.1_final_test_candidate'
BASE = ROOT / 'data/processed/function_gradient_matched/v1.1'
OUTPUT = ROOT / 'outputs/data_audits/function_gradient_matched_v1_1/final_candidate_integrity.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def ids(parquet):
    for batch in parquet.iter_batches(batch_size=1024, columns=['sample_id']):
        yield from batch.column(0).to_pylist()


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    manifest_path = DATASET / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['status'] != 'built_held_out_candidate_not_independently_human_reviewed':
        raise ValueError('unexpected final data status')
    if sha(BASE / 'manifest.json') != manifest['base_manifest_sha256']:
        raise ValueError('base dataset manifest mismatch')
    source_groups, source_materials, source_parents = set(), set(), set()
    for split in ('candidate_train', 'candidate_validation'):
        parquet = pq.ParquetFile(BASE / split / 'produce.parquet')
        for batch in parquet.iter_batches(batch_size=4096, columns=['group_keys', 'material_sha256', 'parent_sample_id']):
            for row in batch.to_pylist():
                source_groups.update(row['group_keys'])
                source_materials.add(row['material_sha256'])
                source_parents.add(row['parent_sample_id'])
    pair_masks, file_checks, counts = {}, {}, collections.Counter()
    group_overlaps, material_overlaps, parent_overlaps, invalid = set(), set(), set(), 0
    forbidden = {'target', 'output_spans', 'reference_json', 'verifier_json', 'source_metadata_json',
                 'quality_json', 'derivation_json'}
    for op_index, op in enumerate(builder.OPS):
        partitions = {}
        for view in ('requests', 'references'):
            rel = f'{view}/{op}.parquet'
            path = DATASET / rel
            parquet = pq.ParquetFile(path)
            fields = set(parquet.schema_arrow.names)
            expected = set(builder.REQUEST_FIELDS if view == 'requests' else builder.REFERENCE_FIELDS)
            file_checks[rel] = {'sha256_matches': sha(path) == manifest['files'][rel]['sha256'],
                                'row_count_matches': parquet.metadata.num_rows == manifest['matched_groups'],
                                'columns_match_contract': fields == expected}
            if view == 'requests' and fields.intersection(forbidden):
                raise ValueError('answer-bearing field in held-out requests')
            if not all(file_checks[rel].values()):
                raise ValueError('held-out partition integrity failure: ' + rel)
            partitions[view] = parquet
        for request_id, reference_id in zip(ids(partitions['requests']), ids(partitions['references']), strict=True):
            if request_id != reference_id:
                raise ValueError('held-out request/reference alignment mismatch')
        columns = ['sample_id', 'pair_id', 'parent_sample_id', 'operation', 'split', 'task_family', 'language',
                   'group_keys', 'material_sha256', 'prompt', 'input_spans']
        for batch in partitions['requests'].iter_batches(batch_size=1024, columns=columns):
            for row in batch.to_pylist():
                pair = row['pair_id']
                if row['operation'] != op or row['split'] != 'final_test' or row['sample_id'] != pair + ':' + op:
                    invalid += 1
                mask = pair_masks.get(pair, 0)
                if mask & (1 << op_index):
                    invalid += 1
                pair_masks[pair] = mask | (1 << op_index)
                group_overlaps.update(source_groups.intersection(row['group_keys']))
                if row['material_sha256'] in source_materials:
                    material_overlaps.add(row['material_sha256'])
                if row['parent_sample_id'] in source_parents:
                    parent_overlaps.add(row['parent_sample_id'])
                cursor = 0
                for span in row['input_spans']:
                    if span['field'] != 'prompt' or span['start'] != cursor or not cursor < span['end'] <= len(row['prompt']):
                        invalid += 1
                        break
                    cursor = span['end']
                if cursor != len(row['prompt']):
                    invalid += 1
                counts[(op, row['task_family'], row['language'])] += 1
    incomplete = sum(mask != 15 for mask in pair_masks.values())
    invalid += incomplete + len(group_overlaps) + len(material_overlaps) + len(parent_overlaps)
    if len(pair_masks) != manifest['matched_groups']:
        invalid += 1
    result = {
        'status': 'automatic_checks_passed' if invalid == 0 else 'automatic_checks_failed',
        'matched_groups': len(pair_masks), 'rows': sum(counts.values()),
        'incomplete_groups': incomplete, 'invalid_count': invalid,
        'train_validation_known_group_overlap': len(group_overlaps),
        'train_validation_exact_material_overlap': len(material_overlaps),
        'train_validation_parent_sample_id_overlap': len(parent_overlaps),
        'final_manifest_sha256': sha(manifest_path), 'partition_checks': file_checks,
        'scope': 'checks IDs, spans, and exact group/material isolation; no reference answer column read',
        'limitations': ['No semantic or human quality review; no near-duplicate or pretraining check.',
                        'The held-out candidate is derived from previously existing v0.10.2 test data.'],
    }
    partial = OUTPUT.with_name(OUTPUT.name + '.partial')
    with partial.open('x', encoding='utf8') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write('\n')
    os.replace(partial, OUTPUT)
    print('FINAL_AUDIT', json.dumps({k: result[k] for k in ('status', 'matched_groups', 'rows',
          'incomplete_groups', 'invalid_count', 'train_validation_known_group_overlap',
          'train_validation_exact_material_overlap', 'train_validation_parent_sample_id_overlap')}), flush=True)
    if invalid:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
