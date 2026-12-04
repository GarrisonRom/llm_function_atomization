#!/usr/bin/env python3
"""Index train and selected unsplit source rows without approving them for use."""
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
import base64
import gzip
import hashlib
import json
import math
import os
import shutil
import time
import traceback
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'outputs/data_audits/raw_record_review_index_20261121_v0_1'
RESERVE = 35 * 1024**3
TRAIN_FAMILIES = {
    'absinth_german_faithfulness', 'ai2_arc', 'alpaca', 'anli', 'aya_dataset',
    'cnn_dailymail_1_0_subset_v0_7', 'coedit', 'fever', 'gsm8k',
    'helpsteer3_process', 'hh_rlhf', 'mmlu_all', 'numinamath_cot', 'oasst1',
    'prosocial_dialog_process', 'ragtruth_de_translated', 'ragtruth_processed',
    'snli', 'squad', 'tydiqa_primary', 'ultrachat_200k', 'ultrafeedback',
    'vitaminc_train_subset', 'wikipedia_zh_20231101', 'wikitext',
}
UNSPLIT = {
    'commitpackft_python/data/python/data.jsonl',
    'dolly_15k/databricks-dolly-15k.jsonl',
    'ultrafeedback_detailed/evol_instruct.jsonl',
    'ultrafeedback_detailed/flan.jsonl',
    'ultrafeedback_detailed/sharegpt.jsonl',
    'ultrafeedback_detailed/ultrachat.jsonl',
}
# Keys name a comparison lead, not necessarily the complete task input.
INPUT_KEYS = {
    'absinth_german_faithfulness': ('text',), 'ai2_arc': ('question',),
    'alpaca': ('instruction', 'input'), 'anli': ('premise', 'hypothesis'),
    'aya_dataset': ('inputs',), 'cnn_dailymail_1_0_subset_v0_7': ('article',),
    'coedit': ('src',), 'fever': ('claim',), 'gsm8k': ('question',),
    'mmlu_all': ('question',), 'numinamath_cot': ('problem',),
    'oasst1': ('text',), 'prosocial_dialog_process': ('context',),
    'ragtruth_de_translated': ('prompt',), 'ragtruth_processed': ('query', 'context'),
    'snli': ('premise', 'hypothesis'), 'squad': ('context', 'question'),
    'tydiqa_primary': ('document_plaintext', 'question_text'),
    'ultrachat_200k': ('prompt',), 'ultrafeedback': ('prompt',),
    'vitaminc_train_subset': ('claim', 'evidence'),
    'wikipedia_zh_20231101': ('text',), 'wikitext': ('text',),
    'dolly_15k': ('instruction', 'context'),
    'ultrafeedback_detailed': ('instruction',),
}
GROUP_KEY = {
    'absinth_german_faithfulness': 'article_id', 'ai2_arc': 'id', 'anli': 'uid',
    'cnn_dailymail_1_0_subset_v0_7': 'id', 'coedit': '_id', 'fever': 'id',
    'oasst1': 'message_tree_id', 'ragtruth_processed': 'id', 'squad': 'id',
    'tydiqa_primary': 'document_url', 'ultrachat_200k': 'prompt_id',
    'ultrafeedback': 'prompt_id', 'vitaminc_train_subset': 'case_id',
    'wikipedia_zh_20231101': 'id', 'commitpackft_python': 'commit',
}
SCHEMA = pa.schema([
    ('source_row_index_zero_based', pa.int64()),
    ('canonical_record_sha256', pa.binary(32)),
    ('normalized_input_lead_sha256', pa.binary(32)),
    ('source_group_as_recorded', pa.string()),
    ('structural_flags', pa.uint8()),
])
FLAG = {'invalid_utf8_or_json': 1, 'no_input_recipe': 2, 'no_comparable_input_or_nonstring_component': 4,
        'replacement_character_in_input': 8, 'source_deleted_true': 16}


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


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'__nonfinite_float__': repr(value)}
    if isinstance(value, bytes):
        return {'__bytes_base64__': base64.b64encode(value).decode('ascii')}
    if isinstance(value, (datetime, date, Decimal)):
        return {'__type__': type(value).__name__, 'value': str(value)}
    return value


def source_hash_map(manifest):
    entries = manifest.get('files', {})
    if isinstance(entries, dict):
        return {k: v.get('sha256') for k, v in entries.items() if isinstance(v, dict)}
    return {(x.get('path') or x.get('name')): x.get('sha256') for x in entries if isinstance(x, dict)}


def eligible(path):
    rel = path.relative_to(RAW).as_posix()
    family = path.relative_to(RAW).parts[0]
    name = path.name.lower()
    if rel in UNSPLIT:
        return 'unsplit_source_review_only'
    if family not in TRAIN_FAMILIES:
        return None
    if not (name.startswith('train') or name.startswith('auxiliary_train')):
        return None
    if name.endswith(('.parquet', '.jsonl', '.jsonl.gz')) or rel == 'prosocial_dialog_process/train.json':
        return 'source_train_review_only'
    return None


def rows(path):
    if path.name.endswith('.parquet'):
        pf = pq.ParquetFile(path)
        i = 0
        for batch in pf.iter_batches(batch_size=256):
            for obj in batch.to_pylist():
                yield i, obj, None
                i += 1
    else:
        opener = gzip.open if path.name.endswith('.gz') else open
        with opener(path, 'rb') as f:
            for i, line in enumerate(f):
                try:
                    yield i, json.loads(line.decode('utf8')), None
                except (UnicodeDecodeError, json.JSONDecodeError) as e:
                    yield i, None, type(e).__name__


def encode_row(obj, family, parse_error):
    flags = 0
    if parse_error or not isinstance(obj, dict):
        return None, None, None, FLAG['invalid_utf8_or_json']
    canonical = json.dumps(safe(obj), ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')
    record_hash = hashlib.sha256(canonical).digest()
    recipe = INPUT_KEYS.get(family)
    input_hash = None
    if recipe is None:
        flags |= FLAG['no_input_recipe']
    else:
        parts = [obj.get(k) for k in recipe]
        if any(not isinstance(v, str) for v in parts) or not any(v.strip() for v in parts if isinstance(v, str)):
            flags |= FLAG['no_comparable_input_or_nonstring_component']
        else:
            if any('\ufffd' in v for v in parts):
                flags |= FLAG['replacement_character_in_input']
            normalized = [' '.join(unicodedata.normalize('NFKC', v).casefold().split()) for v in parts]
            payload = json.dumps(normalized, ensure_ascii=False, separators=(',', ':')).encode('utf8')
            input_hash = hashlib.sha256(payload).digest()
    if obj.get('deleted') is True:
        flags |= FLAG['source_deleted_true']
    group = obj.get(GROUP_KEY.get(family, ''))
    if isinstance(group, (str, int)) and not isinstance(group, bool):
        group = str(group)
    else:
        group = None
    return record_hash, input_hash, group, flags


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 3 * 1024**3:
        raise RuntimeError('less than 38 GiB free before starting')
    OUT.mkdir(parents=True)
    atomic(OUT / 'status.json', {'status': 'discovering_sources'})
    started, entries, counts = time.monotonic(), [], Counter()
    try:
        files = []
        for family_dir in sorted(RAW.iterdir()):
            if not family_dir.is_dir():
                continue
            for path in sorted(family_dir.rglob('*')):
                if path.is_file():
                    kind = eligible(path)
                    if kind:
                        files.append((family_dir, path, kind))
        for family_dir, path, kind in files:
            if shutil.disk_usage(ROOT).free < RESERVE:
                raise RuntimeError('disk reserve reached')
            rel = path.relative_to(ROOT).as_posix()
            rel_family = path.relative_to(family_dir).as_posix()
            fileid = hashlib.sha256(rel.encode('utf8')).hexdigest()[:20]
            item = {'family': family_dir.name, 'source_path': rel, 'scope': kind,
                    'input_keys_for_duplicate_lead': list(INPUT_KEYS.get(family_dir.name, ())),
                    'source_group_key': GROUP_KEY.get(family_dir.name)}
            try:
                mpath = family_dir / 'SOURCE.json'
                manifest = json.loads(mpath.read_text(encoding='utf8'))
                expected = source_hash_map(manifest).get(rel_family)
                actual = sha(path)
                item.update({'source_manifest_sha256': sha(mpath), 'source_manifest_status': manifest.get('status'),
                             'source_file_sha256': actual, 'source_expected_sha256': expected,
                             'source_license_claim': manifest.get('license'),
                             'source_id_as_recorded': manifest.get('repo') or manifest.get('source') or manifest.get('id')})
                if not expected or actual != expected:
                    item['status'] = 'held_missing_or_mismatched_source_hash'
                    counts['files_held_hash'] += 1
                    entries.append(item)
                    continue
                final = OUT / (fileid + '.parquet')
                temp = OUT / (fileid + '.parquet.partial')
                writer = pq.ParquetWriter(temp, SCHEMA, compression='zstd')
                batch, c = [], Counter()
                try:
                    for index, obj, parse_error in rows(path):
                        rh, ih, group, flags = encode_row(obj, family_dir.name, parse_error)
                        batch.append({'source_row_index_zero_based': index, 'canonical_record_sha256': rh,
                                      'normalized_input_lead_sha256': ih, 'source_group_as_recorded': group,
                                      'structural_flags': flags})
                        c['rows'] += 1
                        for name, bit in FLAG.items():
                            if flags & bit:
                                c['lead/' + name] += 1
                        if len(batch) >= 4096:
                            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                            batch.clear()
                    if batch:
                        writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                finally:
                    writer.close()
                os.replace(temp, final)
                item.update({'status': 'indexed_review_only', 'counts': dict(c), 'index_file': final.name,
                             'index_sha256': sha(final), 'index_bytes': final.stat().st_size})
                counts['indexed_files'] += 1
                counts['rows'] += c['rows']
                for key, value in c.items():
                    if key.startswith('lead/'):
                        counts[key] += value
            except Exception as exc:
                item.update({'status': 'failed', 'error': type(exc).__name__ + ': ' + str(exc)})
                counts['files_failed'] += 1
            entries.append(item)
            atomic(OUT / 'status.json', {'status': 'indexing', 'processed_files': len(entries),
                                        'planned_files': len(files), 'counts': dict(counts), 'last_source_path': rel})
            print(json.dumps({'path': rel, 'status': item['status'], 'rows': item.get('counts', {}).get('rows')}, ensure_ascii=False), flush=True)
        manifest = {'status': 'index_complete_with_holds_or_errors' if counts['files_failed'] or counts['files_held_hash'] else 'index_complete_review_only',
                    'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic() - started, 1),
                    'scope': 'explicit source train files and six named unsplit files; no evaluation files read',
                    'counts': dict(counts), 'files': entries, 'flags': FLAG,
                    'script_sha256': sha(Path(__file__)),
                    'limits': [
                        'File rows can duplicate other files, shards, views and datasets; counts are not independent samples.',
                        'No semantic correctness, rights, privacy, function label, training eligibility or test eligibility is decided.',
                        'Input fingerprints compare selected fields and are leads; some are question-only or sentence-only, not full input.',
                        'Exact hashes do not detect paraphrases, translation, semantic near duplicates or pretraining contamination.',
                        'Unsplit material has not been separated from evaluation and is explicitly held as review only.',
                        'Only entries with matching pinned source hashes are processed; other sources require separate handling.',
                        'Original records remain in their pinned files and can be recovered using the file and zero-based row index.',
                    ]}
        atomic(OUT / 'manifest.json', manifest)
        atomic(OUT / 'status.json', {'status': manifest['status'], 'counts': dict(counts), 'planned_files': len(files)})
        print('COMPLETE ' + json.dumps(dict(counts), ensure_ascii=False), flush=True)
    except Exception:
        atomic(OUT / 'status.json', {'status': 'failed', 'counts': dict(counts), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
