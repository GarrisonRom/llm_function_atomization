#!/usr/bin/env python3
"""Build a frozen held-out candidate without printing any reference answers.

Requests and reference payloads are written to separate Parquet files. This
inherits the prior project's test sources; it is not independent human review.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.deps/pyarrow').exists():
    sys.path.insert(0, str(ROOT / '.deps/pyarrow'))
import pyarrow as pa
import pyarrow.parquet as pq
import build_function_gradient_matched_v1_1 as builder

CONFIG = ROOT / 'configs/data/function_gradient_matched_final_v1_1.json'
OPS = builder.OPS
REQUEST_FIELDS = (
    'sample_id', 'pair_id', 'parent_sample_id', 'parent_version', 'split', 'operation',
    'task_family', 'task_variant', 'instruction_variant', 'domain', 'language',
    'instruction_language', 'source_dataset', 'source_revision', 'source_url',
    'source_file', 'source_record_id', 'source_license', 'source_rights_review',
    'group_keys', 'material_sha256', 'prompt', 'input_spans', 'review_status',
)
REFERENCE_FIELDS = ('sample_id', 'pair_id', 'target', 'output_spans', 'reference_json',
                    'verifier_json', 'source_metadata_json', 'quality_json', 'derivation_json')
REQUEST_SCHEMA = pa.schema([builder.SCHEMA.field(name) for name in REQUEST_FIELDS])
REFERENCE_SCHEMA = pa.schema([builder.SCHEMA.field(name) for name in REFERENCE_FIELDS])


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


class Sink:
    def __init__(self, root, batch_size):
        self.root, self.batch_size = root, batch_size
        self.buffers, self.writers = {}, {}

    def add(self, view, row):
        key = (view, row['operation'])
        fields = REQUEST_FIELDS if view == 'requests' else REFERENCE_FIELDS
        self.buffers.setdefault(key, []).append({name: row[name] for name in fields})
        if len(self.buffers[key]) >= self.batch_size:
            self.flush(key)

    def flush(self, key):
        data = self.buffers.get(key, [])
        if not data:
            return
        if key not in self.writers:
            path = self.root / key[0] / (key[1] + '.parquet')
            path.parent.mkdir(parents=True, exist_ok=True)
            schema = REQUEST_SCHEMA if key[0] == 'requests' else REFERENCE_SCHEMA
            self.writers[key] = pq.ParquetWriter(path, schema, compression='zstd')
        schema = REQUEST_SCHEMA if key[0] == 'requests' else REFERENCE_SCHEMA
        self.writers[key].write_table(pa.Table.from_pylist(data, schema=schema))
        data.clear()

    def close(self):
        for key in list(self.buffers):
            self.flush(key)
        for writer in self.writers.values():
            writer.close()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['base_dataset']
    manifest_path = base / 'manifest.json'
    if digest(manifest_path) != cfg['base_manifest_sha256']:
        raise ValueError('base manifest checksum mismatch')
    base_manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    for path_key, hash_key in (('final_test_requests', 'final_test_requests_sha256'),
                               ('final_test_references', 'final_test_references_sha256')):
        if digest(ROOT / cfg[path_key]) != cfg[hash_key]:
            raise ValueError('final source checksum mismatch: ' + path_key)

    known_groups, known_parents, known_materials = set(), set(), set()
    for split in ('candidate_train', 'candidate_validation'):
        rel = split + '/produce.parquet'
        path = base / rel
        if digest(path) != base_manifest['files'][rel]['sha256']:
            raise ValueError('base produce partition checksum mismatch ' + rel)
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=4096, columns=['group_keys', 'parent_sample_id', 'material_sha256']):
            for row in batch.to_pylist():
                known_groups.update(row['group_keys'])
                known_parents.add(row['parent_sample_id'])
                known_materials.add(row['material_sha256'])

    destination = ROOT / cfg['output_directory']
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    partial.mkdir(parents=True)
    sink = Sink(partial, cfg['batch_rows'])
    source_counts, groups, rejects, counts, sample_ids = collections.Counter(), set(), collections.Counter(), collections.Counter(), set()
    known_test_groups, material_hashes = set(), set()
    actual_source_rows = 0
    with (ROOT / cfg['final_test_requests']).open(encoding='utf8') as requests, \
         (ROOT / cfg['final_test_references']).open(encoding='utf8') as references:
        for qline, aline in zip(requests, references, strict=True):
            q, a = json.loads(qline), json.loads(aline)
            actual_source_rows += 1
            if q['sample_id'] != a['sample_id']:
                raise ValueError('request/reference ID mismatch')
            if not isinstance(a.get('group_keys'), list) or not a['group_keys']:
                raise ValueError('held-out source missing group identifiers')
            if known_groups.intersection(a['group_keys']) or q['sample_id'] in known_parents:
                raise ValueError('held-out group or source ID overlaps train/validation')
            row = {**a, **q}
            row['candidate_split'] = 'final_test'
            row['_version'] = 'v0.10.2'
            family, make = builder.classify(row)
            if not make:
                continue
            source_counts[family] += 1
            generated, reason = make(row, cfg)
            if reason:
                rejects[(family, reason)] += 1
                continue
            builder.validate_group(generated, row)
            if generated[0]['material_sha256'] in known_materials:
                rejects[(family, 'exact_material_overlaps_train_or_validation')] += 1
                continue
            pair_id = generated[0]['pair_id']
            if pair_id in groups:
                raise ValueError('duplicate held-out pair ID')
            groups.add(pair_id)
            known_test_groups.update(row['group_keys'])
            material_hashes.add(generated[0]['material_sha256'])
            for item in generated:
                if item['sample_id'] in sample_ids:
                    raise ValueError('duplicate held-out sample ID')
                sample_ids.add(item['sample_id'])
                counts[(item['operation'], item['task_family'], item['language'])] += 1
                sink.add('requests', item)
                sink.add('references', item)
    if actual_source_rows != cfg['expected_final_source_rows']:
        raise ValueError('unexpected number of parent final records')
    if not groups:
        raise ValueError('no eligible final test pairs')
    sink.close()
    files = {}
    for path in sorted(partial.glob('*/*.parquet')):
        rel = str(path.relative_to(partial)).replace('\\', '/')
        metadata = pq.ParquetFile(path).metadata
        if metadata.num_rows != len(groups):
            raise ValueError('held-out partition count mismatch ' + rel)
        files[rel] = {'rows': metadata.num_rows, 'bytes': path.stat().st_size, 'sha256': digest(path)}
    if len(files) != 8:
        raise ValueError('held-out partitions missing')
    flat = lambda counter: [{'keys': list(key), 'count': count} for key, count in sorted(counter.items())]
    manifest = {
        'dataset_id': cfg['dataset_id'], 'version': cfg['version'],
        'status': 'built_held_out_candidate_not_independently_human_reviewed',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'config_sha256': digest(CONFIG), 'builder_sha256': digest(Path(__file__)),
        'shared_builder_sha256': digest(ROOT / 'scripts/build_function_gradient_matched_v1_1.py'),
        'base_manifest_sha256': cfg['base_manifest_sha256'],
        'parent_requests_sha256': cfg['final_test_requests_sha256'],
        'parent_references_sha256': cfg['final_test_references_sha256'],
        'parent_final_records_read': actual_source_rows, 'eligible_parent_records_by_family': dict(source_counts),
        'excluded_records': flat(rejects), 'matched_groups': len(groups),
        'distinct_material_sha256': len(material_hashes), 'rows': len(groups) * 4,
        'rows_by_operation_family_language': flat(counts), 'files': files,
        'known_train_validation_group_intersection': 0,
        'known_train_validation_parent_sample_id_intersection': 0,
        'known_train_validation_exact_material_intersection': 0,
        'scope': 'Exact supplied source groups, source IDs, and builder-defined material hashes only.',
        'limitations': [
            'Derived from the previously held-out v0.10.2 source, not a fresh independently collected benchmark.',
            'May share sources or templates with training and development; near duplicates and pretraining exposure are not ruled out.',
            'Answer targets and rule-generated claims are not independently human-reviewed.',
            'Reading Judge and Choose are exact string checks and artificial negatives; table and code families are synthetic.',
            'For final evaluation keep references inaccessible to prompt/skill development and report source and task family separately.',
        ],
    }
    (partial / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('FINAL_BUILD_COMPLETE', json.dumps({'groups': len(groups), 'rows': len(groups) * 4,
          'parent_rows': actual_source_rows, 'excluded': flat(rejects), 'destination': str(destination)},
          ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
