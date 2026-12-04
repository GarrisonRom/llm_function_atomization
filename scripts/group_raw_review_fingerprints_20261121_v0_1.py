#!/usr/bin/env python3
"""Build a disk-backed duplicate-lead table from a finished raw row index."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import sqlite3
import time
import traceback

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'outputs/data_audits/raw_record_review_index_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/raw_fingerprint_groups_20261121_v0_1'
RESERVE = 35 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    os.replace(tmp, path)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 5 * 1024**3:
        raise RuntimeError('less than 40 GiB free before starting')
    src_manifest = INPUT / 'manifest.json'
    manifest = json.loads(src_manifest.read_text(encoding='utf8'))
    if manifest['status'] not in ('index_complete_review_only', 'index_complete_with_holds_or_errors'):
        raise RuntimeError('source row index has not finished')
    OUT.mkdir(parents=True)
    started = time.monotonic()
    atomic(OUT / 'status.json', {'status': 'opening_database'})
    try:
        db_path = OUT / 'fingerprint_groups.sqlite'
        db = sqlite3.connect(db_path)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=NORMAL')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA cache_size=-131072')
        db.execute('CREATE TABLE files (file_id INTEGER PRIMARY KEY, family TEXT NOT NULL, source_path TEXT NOT NULL, scope TEXT NOT NULL, index_file TEXT NOT NULL)')
        db.execute('CREATE TABLE fingerprints (kind INTEGER NOT NULL, digest BLOB NOT NULL, file_id INTEGER NOT NULL, row_index INTEGER NOT NULL, family_id INTEGER NOT NULL)')
        items = [x for x in manifest['files'] if x['status'] == 'indexed_review_only']
        families = {name: i for i, name in enumerate(sorted({x['family'] for x in items}))}
        counts = Counter()
        for file_id, item in enumerate(items):
            if shutil.disk_usage(ROOT).free < RESERVE:
                raise RuntimeError('disk reserve reached while loading')
            path = INPUT / item['index_file']
            if sha(path) != item['index_sha256']:
                raise RuntimeError('source index checksum mismatch: ' + str(path))
            db.execute('INSERT INTO files VALUES (?, ?, ?, ?, ?)',
                       (file_id, item['family'], item['source_path'], item['scope'], item['index_file']))
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=8192, columns=['source_row_index_zero_based', 'canonical_record_sha256', 'normalized_input_lead_sha256']):
                values = []
                for row in batch.to_pylist():
                    for kind, field in ((0, 'canonical_record_sha256'), (1, 'normalized_input_lead_sha256')):
                        digest = row[field]
                        if digest is not None:
                            values.append((kind, digest, file_id, row['source_row_index_zero_based'], families[item['family']]))
                            counts['canonical_record_fingerprints' if kind == 0 else 'normalized_input_fingerprints'] += 1
                db.executemany('INSERT INTO fingerprints VALUES (?, ?, ?, ?, ?)', values)
            db.commit()
            counts['files_loaded'] += 1
            atomic(OUT / 'status.json', {'status': 'loading', 'counts': dict(counts), 'planned_files': len(items), 'last_source_path': item['source_path']})
            print('LOADED ' + item['source_path'], flush=True)
        atomic(OUT / 'status.json', {'status': 'building_database_index', 'counts': dict(counts)})
        db.execute('CREATE INDEX fingerprints_kind_digest ON fingerprints(kind, digest)')
        db.commit()
        if shutil.disk_usage(ROOT).free < RESERVE:
            raise RuntimeError('disk reserve reached before grouping')
        atomic(OUT / 'status.json', {'status': 'grouping', 'counts': dict(counts)})
        db.execute('CREATE TABLE duplicate_groups AS SELECT kind, digest, COUNT(*) AS record_rows, COUNT(DISTINCT file_id) AS file_count, COUNT(DISTINCT family_id) AS family_count FROM fingerprints GROUP BY kind, digest HAVING COUNT(*) > 1')
        db.execute('CREATE UNIQUE INDEX duplicate_group_key ON duplicate_groups(kind, digest)')
        db.commit()
        summaries = []
        for kind, name in ((0, 'canonical_record'), (1, 'normalized_input_lead')):
            q = db.execute('SELECT COUNT(*), COALESCE(SUM(record_rows),0), COALESCE(SUM(file_count > 1),0), COALESCE(SUM(family_count > 1),0) FROM duplicate_groups WHERE kind=?', (kind,)).fetchone()
            summaries.append({'kind': name, 'duplicate_groups': q[0], 'rows_in_duplicate_groups': q[1],
                              'groups_with_multiple_files': q[2], 'groups_with_multiple_families': q[3]})
        db.close()
        result = {'status': 'duplicate_leads_built_not_deduplicated_or_split_isolation',
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic() - started, 1),
                  'source_index_manifest_sha256': sha(src_manifest), 'source_index_status': manifest['status'],
                  'counts': dict(counts), 'groups': summaries,
                  'database_file': db_path.name, 'database_bytes': db_path.stat().st_size, 'database_sha256': sha(db_path),
                  'kind_mapping': {'0': 'canonical_record_sha256', '1': 'normalized_input_lead_sha256'},
                  'script_sha256': sha(Path(__file__)),
                  'limits': [
                      'Only successfully indexed source train and explicitly unsplit files are included; no protected evaluation file was read.',
                      'Groups count file rows, not independent samples or confirmed errors.',
                      'Normalized input hashes use source-specific selected fields; identical question text can have different choices or contexts.',
                      'No paraphrase, translation, cross-language, semantic-near-duplicate or pretraining check is performed.',
                      'No record is removed and no train/development/test split is declared independent by this index.',
                  ]}
        atomic(OUT / 'manifest.json', result)
        atomic(OUT / 'status.json', {'status': 'complete', 'counts': dict(counts), 'groups': summaries})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception:
        atomic(OUT / 'status.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
