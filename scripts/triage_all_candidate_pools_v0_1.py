#!/usr/bin/env python3
"""Screen complete train-side candidate pools for narrow structural signals.

No reference correctness, functional fit, quality label, or split is decided.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import sqlite3
import time
import traceback

from inventory_broad_function_candidates_v0_1 import normalize_record


ROOT = Path('/root/autodl-tmp/llm_function_atomization')
BASE = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1'
INVENTORY = BASE / 'summary.json'
DEST = BASE / 'all_candidate_structural_triage_v0_1'
STAGE = BASE / 'all_candidate_structural_triage_v0_1.partial'
RESERVE = 35 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    temp.replace(path)


def paths_with_replacement(value, prefix):
    if isinstance(value, str):
        if '\ufffd' in value:
            yield prefix
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from paths_with_replacement(child, prefix + '[' + str(i) + ']')
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from paths_with_replacement(child, prefix + '.' + str(key))


def empty(value):
    return value is None or (isinstance(value, str) and not value.strip()) or (
        isinstance(value, (dict, list)) and not value)


def group_keys(row):
    keys = row.get('group_keys') or []
    if not isinstance(keys, list):
        raise ValueError('group_keys must be a list')
    keys = list(keys)
    for name in ('context_group', 'prompt_group', 'content_group', 'source_group'):
        value = row.get(name)
        if value:
            keys.append(value)
    if not all(isinstance(key, str) and key for key in keys):
        raise ValueError('group keys must be nonempty strings')
    return sorted(set(keys))


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('triage output or partial output already exists')
    if shutil.disk_usage(ROOT).free < RESERVE + 5 * 1024**3:
        raise RuntimeError('less than 40 GiB free before audit')
    inventory = json.loads(INVENTORY.read_text(encoding='utf8'))
    if inventory['status'] != 'inventory_complete_review_pending':
        raise ValueError('source inventory is not complete')
    STAGE.mkdir()
    started = time.monotonic()
    counts, per_pool = Counter(), {}
    db = None
    state = {'status': 'checking_input_hashes', 'rows_read': 0}
    write_json(STAGE / 'status.json', state)
    try:
        for item in inventory['input_files']:
            actual = sha(ROOT / item['path'])
            if actual != item['sha256']:
                raise ValueError('source hash mismatch: ' + item['path'])
            print('INPUT_HASH_OK', item['pool'], flush=True)

        db = sqlite3.connect(str(STAGE / 'recorded_groups.sqlite3'))
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=NORMAL')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA cache_size=-65536')
        db.execute('CREATE TABLE memberships (group_key TEXT NOT NULL, pool TEXT NOT NULL, sample_id TEXT NOT NULL)')
        pending = []
        progress = 0.0
        with gzip.open(STAGE / 'record_flags.jsonl.gz', 'wt', encoding='utf8', newline='\n') as flags:
            for source in inventory['input_files']:
                pool, path = source['pool'], ROOT / source['path']
                pool_counts = Counter()
                opener = gzip.open if path.suffix == '.gz' else open
                with opener(path, 'rt', encoding='utf8') as stream:
                    for line in stream:
                        row = json.loads(line)
                        meta = normalize_record(pool, row)
                        sid = row['sample_id']
                        field = 'target' if 'target' in row else 'reference'
                        target = row.get(field)
                        paths = list(paths_with_replacement(row.get('input'), 'input'))
                        paths += list(paths_with_replacement(target, field))
                        missing = empty(target)
                        keys = group_keys(row)
                        pool_counts['records'] += 1
                        pool_counts['replacement_character_records'] += int(bool(paths))
                        pool_counts['empty_or_absent_target_field_records'] += int(missing)
                        pool_counts['no_recorded_group_keys'] += int(not keys)
                        counts['records'] += 1
                        if paths or missing or not keys:
                            flag = {'pool': pool, 'sample_id': sid,
                                    'reference_type': meta['reference_type']}
                            if paths:
                                flag['replacement_character_paths'] = paths
                            if missing:
                                flag['empty_or_absent_target_field'] = field
                            if not keys:
                                flag['no_recorded_group_keys'] = True
                            flags.write(json.dumps(flag, ensure_ascii=False, separators=(',', ':')) + '\n')
                        pending.extend((key, pool, sid) for key in keys)
                        if len(pending) >= 5000:
                            db.executemany('INSERT INTO memberships VALUES (?,?,?)', pending)
                            pending.clear()
                        if time.monotonic() - progress > 20:
                            if shutil.disk_usage(ROOT).free < RESERVE:
                                raise RuntimeError('disk reserve below 35 GiB during audit')
                            state = {'status': 'scanning', 'current_pool': pool,
                                     'rows_read': counts['records'],
                                     'elapsed_seconds': round(time.monotonic() - started, 1)}
                            write_json(STAGE / 'status.json', state)
                            print('PROGRESS', json.dumps(state), flush=True)
                            progress = time.monotonic()
                if pool_counts['records'] != source['rows_read']:
                    raise ValueError('source row count changed: ' + pool)
                per_pool[pool] = dict(pool_counts)
                db.commit()
                print('POOL_COMPLETE', pool, pool_counts['records'], flush=True)
        if pending:
            db.executemany('INSERT INTO memberships VALUES (?,?,?)', pending)
        db.commit()
        state = {'status': 'indexing_recorded_groups', 'rows_read': counts['records'],
                 'elapsed_seconds': round(time.monotonic() - started, 1)}
        write_json(STAGE / 'status.json', state)
        print('INDEXING_GROUPS', flush=True)
        db.execute('CREATE INDEX membership_key_idx ON memberships(group_key, pool, sample_id)')
        db.execute('CREATE TABLE shared_keys AS SELECT group_key FROM memberships GROUP BY group_key HAVING COUNT(DISTINCT pool)>1')
        db.execute('CREATE UNIQUE INDEX shared_keys_idx ON shared_keys(group_key)')
        shared_count = db.execute('SELECT COUNT(*) FROM shared_keys').fetchone()[0]
        db.execute('CREATE TABLE linked_records AS SELECT DISTINCT m.pool, m.sample_id FROM memberships m JOIN shared_keys s USING(group_key)')
        linked_count = db.execute('SELECT COUNT(*) FROM linked_records').fetchone()[0]
        db.commit()
        with gzip.open(STAGE / 'shared_group_members.jsonl.gz', 'wt', encoding='utf8', newline='\n') as out:
            query = ('SELECT DISTINCT m.group_key,m.pool,m.sample_id FROM memberships m '
                     'JOIN shared_keys s USING(group_key) ORDER BY m.group_key,m.pool,m.sample_id')
            for key, pool, sid in db.execute(query):
                out.write(json.dumps({'recorded_group_key': key, 'pool': pool, 'sample_id': sid},
                                     ensure_ascii=False, separators=(',', ':')) + '\n')
        db.close()
        db = None
        if counts['records'] != inventory['counts']['rows_total']:
            raise ValueError('total differs from earlier inventory')
        report = {
            'status': 'structural_screen_complete_semantic_review_pending',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.monotonic() - started, 1),
            'inventory_sha256': sha(INVENTORY),
            'script_sha256': sha(Path(__file__)),
            'source_inputs': inventory['input_files'],
            'records': counts['records'],
            'per_pool': per_pool,
            'cross_pool_shared_exact_recorded_keys': shared_count,
            'linked_distinct_pool_sample_ids': linked_count,
            'outputs_sha256': {'record_flags.jsonl.gz': sha(STAGE / 'record_flags.jsonl.gz'),
                               'shared_group_members.jsonl.gz': sha(STAGE / 'shared_group_members.jsonl.gz')},
            'limits': [
                'Source candidate pools may overlap; counts are records, not independent samples.',
                'Flags are structural leads, not accepted or rejected semantic labels.',
                'U+FFFD can be intentional; an absent selected target can have source-specific explanations.',
                'Exact group-key overlap is neither necessarily duplicate content nor evidence of leakage.',
                'Different group keys can still point to related or near-duplicate material.',
                'This scan does not read final-test data or establish a holdout.',
            ],
        }
        write_json(STAGE / 'summary.json', report)
        write_json(STAGE / 'status.json', report)
        STAGE.rename(DEST)
        print('TRIAGE_COMPLETE', json.dumps({'records': counts['records'],
              'shared_keys': shared_count, 'linked_records': linked_count,
              'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        if db is not None:
            db.close()
        write_json(STAGE / 'status.json', {'status': 'failed_or_interrupted',
                   'error': str(exc), 'traceback': traceback.format_exc(),
                   'last_state': state, 'rows_read': counts['records']})
        raise


if __name__ == '__main__':
    main()
