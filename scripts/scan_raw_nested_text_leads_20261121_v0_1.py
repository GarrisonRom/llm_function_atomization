#!/usr/bin/env python3
"""Find replacement and control characters in all nested source-row strings."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re
import shutil
import time
import traceback

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'outputs/data_audits/raw_record_review_index_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/raw_nested_text_leads_20261121_v0_1'
INDEX_SCRIPT = ROOT / 'scripts/index_raw_review_sources_20261121_v0_1.py'
RESERVE = 35 * 1024**3
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
SCHEMA = pa.schema([('source_row_index_zero_based', pa.int64()), ('field_path', pa.string()),
                    ('replacement_character_count', pa.int32()), ('control_character_count', pa.int32())])


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    os.replace(tmp, path)


def walk(value, path='$'):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from walk(item, path + '.' + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from walk(item, path + '[' + str(index) + ']')


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * 1024**3:
        raise RuntimeError('less than 37 GiB free before starting')
    mpath = INPUT / 'manifest.json'
    manifest = json.loads(mpath.read_text(encoding='utf8'))
    if manifest['status'] not in ('index_complete_review_only', 'index_complete_with_holds_or_errors'):
        raise RuntimeError('source row index has not finished')
    if sha(INDEX_SCRIPT) != manifest['script_sha256']:
        raise RuntimeError('row-reader script differs from indexed script')
    spec = importlib.util.spec_from_file_location('raw_index_reader', INDEX_SCRIPT)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    OUT.mkdir(parents=True)
    atomic(OUT / 'status.json', {'status': 'starting'})
    start, counts, entries = time.monotonic(), Counter(), []
    try:
        items = [x for x in manifest['files'] if x['status'] == 'indexed_review_only']
        for item in items:
            if shutil.disk_usage(ROOT).free < RESERVE:
                raise RuntimeError('disk reserve reached')
            path = ROOT / item['source_path']
            if sha(path) != item['source_file_sha256']:
                raise RuntimeError('source hash mismatch: ' + str(path))
            dest = OUT / item['index_file']
            tmp = dest.with_name(dest.name + '.partial')
            writer = pq.ParquetWriter(tmp, SCHEMA, compression='zstd')
            batch, c = [], Counter()
            try:
                for index, row, error in reader.rows(path):
                    c['rows_seen'] += 1
                    if error or not isinstance(row, dict):
                        c['unreadable_rows'] += 1
                        continue
                    hit_replacement, hit_control = False, False
                    for field, value in walk(row):
                        replacement = value.count('\ufffd')
                        control = sum(1 for _ in CONTROL.finditer(value))
                        if replacement or control:
                            hit_replacement |= bool(replacement)
                            hit_control |= bool(control)
                            c['flagged_fields'] += 1
                            batch.append({'source_row_index_zero_based': index, 'field_path': field,
                                          'replacement_character_count': replacement, 'control_character_count': control})
                        if len(batch) >= 4096:
                            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                            batch.clear()
                    c['rows_with_replacement_character'] += int(hit_replacement)
                    c['rows_with_control_character'] += int(hit_control)
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            finally:
                writer.close()
            os.replace(tmp, dest)
            if c['rows_seen'] != item['counts']['rows']:
                raise RuntimeError('row count differs from indexed input: ' + str(path))
            entries.append({'family': item['family'], 'source_path': item['source_path'],
                            'source_file_sha256': item['source_file_sha256'], 'scope': item['scope'],
                            'counts': dict(c), 'flags_file': dest.name, 'flags_sha256': sha(dest)})
            counts.update(c)
            counts['files_scanned'] += 1
            atomic(OUT / 'status.json', {'status': 'scanning', 'counts': dict(counts), 'planned_files': len(items), 'last_source_path': item['source_path']})
            print(json.dumps({'path': item['source_path'], 'counts': dict(c)}, ensure_ascii=False), flush=True)
        result = {'status': 'nested_text_quality_leads_not_semantic_acceptance',
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic() - start, 1),
                  'source_index_manifest_sha256': sha(mpath), 'source_index_status': manifest['status'],
                  'source_index_script_sha256': sha(INDEX_SCRIPT), 'counts': dict(counts), 'files': entries,
                  'script_sha256': sha(Path(__file__)),
                  'definitions': {'replacement_character': 'Unicode U+FFFD',
                                  'control_character': 'U+0000..001F except tab/newline/carriage return, plus U+007F..009F'},
                  'limits': ['Flags are leads, not errors: controls and replacement characters can be intentional.',
                             'No source text is altered or removed; absence of these characters does not prove correct encoding or semantics.',
                             'Only successfully indexed source train and explicitly unsplit files are scanned; protected evaluation files are not opened.',
                             'Rows can overlap across files and views; counts are not unique examples or error rates.',
                             'This scan does not detect all mojibake, meaning changes, privacy, licensing or model-generated annotation errors.']}
        atomic(OUT / 'manifest.json', result)
        atomic(OUT / 'status.json', {'status': 'complete', 'counts': dict(counts), 'planned_files': len(items)})
        print('COMPLETE ' + json.dumps(dict(counts)), flush=True)
    except Exception:
        atomic(OUT / 'status.json', {'status': 'failed', 'counts': dict(counts), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
