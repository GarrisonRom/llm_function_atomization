#!/usr/bin/env python3
"""Index four candidate views for conservative, traceable repair.

The index does not make a training-quality or license determination.  It reads
candidate train and validation, never a protected final test set.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import sqlite3
import time
import traceback
import unicodedata

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / 'outputs/data_audits/random_semantic_review_gate_20261122_v0_14'
OUT = ROOT / 'outputs/data_audits/candidate_batch_repair_20261122_v0_1'
FILES = [
    ('v0.9.1', 'train', 'master_v0.9.1.parquet'),
    ('v0.9.1', 'validation', 'master_v0.9.1_candidate_validation.parquet'),
    ('v0.10.1', 'train', 'master_v0.10.1.parquet'),
    ('v0.10.1', 'validation', 'master_v0.10.1_candidate_validation.parquet'),
]
COLS = ['source_path', 'source_sha256', 'source_line_one_based', 'sample_id',
        'split_as_recorded', 'recorded_group_keys', 'known_hold_combined_v16']
RESERVE = 30 * 1024**3


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def key(value):
    return sha256(canonical(value)).digest()


def normalized(value):
    # A review lead only: normalization can change code and proper names.
    if isinstance(value, str):
        return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    return value


def status(value):
    p = OUT / 'status.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16384, columns=columns):
        yield from batch.to_pylist()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 8 * 1024**3:
        raise RuntimeError('insufficient free space before indexing')
    gate_manifest_path = GATE / 'manifest.json'
    gm = json.loads(gate_manifest_path.read_text(encoding='utf-8'))
    for _, _, name in FILES:
        if digest(GATE / name) != gm['outputs'][name]['sha256']:
            raise ValueError('gate fingerprint mismatch: ' + name)
    OUT.mkdir(parents=True)
    started = time.monotonic()
    counts = Counter()
    try:
        status({'status': 'collecting_validation_group_keys'})
        val_keys = set()
        for _, split, name in FILES:
            if split == 'validation':
                for r in rows(GATE / name, ['recorded_group_keys']):
                    val_keys.update(r['recorded_group_keys'] or [])
        counts['validation_distinct_recorded_group_keys'] = len(val_keys)
        db = sqlite3.connect(OUT / 'index.sqlite')
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=NORMAL')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA cache_size=-131072')
        db.executescript('''
            CREATE TABLE files(fid INTEGER PRIMARY KEY, version TEXT NOT NULL, split TEXT NOT NULL,
                source_path TEXT NOT NULL, source_sha256 TEXT NOT NULL, gate_name TEXT NOT NULL, rows INTEGER NOT NULL);
            CREATE TABLE records(rid INTEGER PRIMARY KEY, fid INTEGER NOT NULL, line_no INTEGER NOT NULL,
                sample_id TEXT NOT NULL, operation TEXT, function_id TEXT, language TEXT, dataset TEXT,
                known_hold INTEGER NOT NULL, invalid_contract INTEGER NOT NULL, shared_val_group INTEGER NOT NULL,
                input_hash BLOB NOT NULL, contract_hash BLOB NOT NULL, normalized_input_hash BLOB NOT NULL,
                group_keys TEXT NOT NULL, UNIQUE(fid,line_no));
        ''')
        group_prefix = Counter()
        by_file = []
        for fid, (version, split, gate_name) in enumerate(FILES):
            if shutil.disk_usage(ROOT).free < RESERVE:
                raise RuntimeError('disk reserve reached')
            src_rel = f'data/processed/functional_atoms/{version}/master/candidate_{split}.jsonl'
            src = ROOT / src_rel
            gate_iter = iter(rows(GATE / gate_name, COLS))
            source_hash = sha256()
            buffer = []
            local = Counter()
            expected_sha = None
            with src.open('rb') as stream:
                for line_no, raw in enumerate(stream, 1):
                    source_hash.update(raw)
                    rec = json.loads(raw)
                    g = next(gate_iter, None)
                    if g is None:
                        raise ValueError(f'gate ended early: {src_rel}:{line_no}')
                    if expected_sha is None:
                        expected_sha = g['source_sha256']
                    if (g['source_path'] != src_rel or g['source_sha256'] != expected_sha or
                        g['source_line_one_based'] != line_no or g['sample_id'] != rec.get('sample_id') or
                        g['split_as_recorded'] != 'candidate_' + split or
                        rec.get('candidate_split') != 'candidate_' + split or
                        g['recorded_group_keys'] != rec.get('group_keys') or
                        g['known_hold_combined_v16'] is None):
                        raise ValueError(f'gate/source identity mismatch: {src_rel}:{line_no}')
                    inp, ref = rec.get('input'), rec.get('reference')
                    invalid = not (isinstance(inp, dict) and isinstance(ref, dict) and
                                   isinstance(rec.get('operation'), str) and
                                   isinstance(rec.get('function_id'), str) and
                                   isinstance(rec.get('language'), str))
                    task = [rec.get('operation'), rec.get('function_id'), rec.get('language'), inp]
                    contract = {'reference': ref, 'has_evaluation': 'evaluation' in rec,
                                'evaluation': rec.get('evaluation')}
                    common = val_keys.intersection(g['recorded_group_keys'] or []) if split == 'train' else set()
                    for prefix in {str(x).split(':', 1)[0] for x in common}:
                        group_prefix[prefix] += 1
                    ds = rec.get('source') or {}
                    dataset = ds.get('dataset_id') if isinstance(ds, dict) else None
                    buffer.append((fid, line_no, rec['sample_id'], rec.get('operation'), rec.get('function_id'),
                                   rec.get('language'), dataset, int(g['known_hold_combined_v16']), int(invalid),
                                   int(bool(common)), key(task), key(contract), key(normalized(task)),
                                   json.dumps(g['recorded_group_keys'] or [], ensure_ascii=False)))
                    local.update(rows=1, known_hold=int(g['known_hold_combined_v16']),
                                 invalid_contract=int(invalid), shared_validation_group=int(bool(common)))
                    if len(buffer) >= 5000:
                        db.executemany('''INSERT INTO records(fid,line_no,sample_id,operation,function_id,language,dataset,
                            known_hold,invalid_contract,shared_val_group,input_hash,contract_hash,normalized_input_hash,group_keys)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', buffer)
                        buffer.clear()
                    if line_no % 100000 == 0:
                        db.commit()
                        status({'status': 'indexing', 'file': src_rel, 'file_rows': line_no,
                                'previous_rows': counts['rows'], 'elapsed_seconds': round(time.monotonic() - started, 1)})
                        print('indexed', src_rel, line_no, flush=True)
            if buffer:
                db.executemany('''INSERT INTO records(fid,line_no,sample_id,operation,function_id,language,dataset,
                    known_hold,invalid_contract,shared_val_group,input_hash,contract_hash,normalized_input_hash,group_keys)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', buffer)
            if next(gate_iter, None) is not None:
                raise ValueError('gate has extra rows: ' + gate_name)
            actual_sha = source_hash.hexdigest()
            if actual_sha != expected_sha or local['rows'] != gm['outputs'][gate_name]['rows']:
                raise ValueError('source hash or count mismatch: ' + src_rel)
            db.execute('INSERT INTO files VALUES (?,?,?,?,?,?,?)',
                       (fid, version, split, src_rel, actual_sha, gate_name, local['rows']))
            db.commit()
            counts.update(local)
            by_file.append({'file': src_rel, 'sha256': actual_sha, **dict(local)})
            print('finished', src_rel, local['rows'], flush=True)
        status({'status': 'building_input_index', 'counts': dict(counts)})
        db.execute('CREATE INDEX records_input ON records(input_hash)')
        db.commit()
        status({'status': 'grouping_exact_input', 'counts': dict(counts)})
        db.execute('''CREATE TABLE input_groups AS
            SELECT input_hash, COUNT(*) n, COUNT(DISTINCT contract_hash) contracts,
                   MAX(known_hold) has_known_hold, MAX(invalid_contract) has_invalid,
                   MAX(CASE WHEN files.split='validation' THEN 1 ELSE 0 END) has_validation,
                   MIN(CASE WHEN files.split='validation' THEN rid END) first_validation,
                   MIN(CASE WHEN files.split='train' THEN rid END) first_train
            FROM records JOIN files USING(fid) GROUP BY input_hash HAVING COUNT(*)>1''')
        db.execute('CREATE UNIQUE INDEX input_groups_hash ON input_groups(input_hash)')
        db.commit()
        status({'status': 'building_normalized_lead_index', 'counts': dict(counts)})
        db.execute('CREATE INDEX records_normalized ON records(normalized_input_hash)')
        db.commit()
        db.execute('''CREATE TABLE normalized_groups AS
            SELECT normalized_input_hash, COUNT(*) n, COUNT(DISTINCT input_hash) distinct_inputs,
                   MIN(CASE WHEN files.split='train' THEN 1 ELSE 0 END) min_train,
                   MAX(CASE WHEN files.split='train' THEN 1 ELSE 0 END) max_train
            FROM records JOIN files USING(fid) GROUP BY normalized_input_hash
            HAVING COUNT(DISTINCT input_hash)>1''')
        db.execute('CREATE UNIQUE INDEX normalized_groups_hash ON normalized_groups(normalized_input_hash)')
        db.commit()
        counts['input_groups_repeated'] = db.execute('SELECT COUNT(*) FROM input_groups').fetchone()[0]
        counts['input_group_rows'] = db.execute('SELECT COALESCE(SUM(n),0) FROM input_groups').fetchone()[0]
        counts['multi_contract_input_groups'] = db.execute('SELECT COUNT(*) FROM input_groups WHERE contracts>1').fetchone()[0]
        counts['multi_contract_input_rows'] = db.execute('SELECT COALESCE(SUM(n),0) FROM input_groups WHERE contracts>1').fetchone()[0]
        counts['normalized_lead_groups'] = db.execute('SELECT COUNT(*) FROM normalized_groups').fetchone()[0]
        counts['normalized_lead_rows'] = db.execute('SELECT COALESCE(SUM(n),0) FROM normalized_groups').fetchone()[0]
        counts['normalized_lead_cross_split_groups'] = db.execute('SELECT COUNT(*) FROM normalized_groups WHERE min_train=0 AND max_train=1').fetchone()[0]
        db.close()
        result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'index_complete_not_training_approval',
                  'elapsed_seconds': round(time.monotonic()-started, 1), 'counts': dict(counts), 'files': by_file,
                  'shared_validation_group_key_prefix_rows': dict(group_prefix),
                  'gate_manifest_sha256': digest(gate_manifest_path), 'script_sha256': digest(Path(__file__)),
                  'index_sha256': digest(OUT/'index.sqlite'), 'index_bytes': (OUT/'index.sqlite').stat().st_size,
                  'limits': ['Candidate views, not independent material counts; final test not read.',
                    'Exact task compares operation, function, language and full structured input; contract includes full reference and evaluation.',
                    'A normalized match is a review lead only and must not be automatically deleted.',
                    'Different function IDs, paraphrases, translations and unrecorded material groups can be missed.',
                    'No source license, privacy, semantic quality or downstream scorer is approved by this index.']}
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        status({'status':'complete', 'counts':dict(counts)})
        print(json.dumps({'status':'complete','counts':dict(counts)},ensure_ascii=False),flush=True)
    except BaseException:
        status({'status':'failed','traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
