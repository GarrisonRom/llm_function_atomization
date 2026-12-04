#!/usr/bin/env python3
"""Reconstruct source-train OASST paths as review material, not SFT data."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/processed/multilingual_source_review_staging_20261121_v0_1/oasst1_train_messages.review.jsonl.gz'
INPUT_MANIFEST = INPUT.parent / 'manifest.json'
OUT = ROOT / 'data/processed/oasst1_conversation_review_staging_20261121_v0_1'
RESERVE = 35 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    os.replace(tmp, path)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 1024**3:
        raise RuntimeError('less than 36 GiB free before starting')
    source_manifest = json.loads(INPUT_MANIFEST.read_text(encoding='utf8'))
    spec = next(x for x in source_manifest['sources'] if x['name'] == 'oasst1_train_messages')
    if sha(INPUT) != spec['output_sha256']:
        raise RuntimeError('input staging checksum mismatch')
    OUT.mkdir(parents=True)
    write_json(OUT / 'status.json', {'status': 'reading_messages'})
    started = time.monotonic()
    try:
        records, duplicate_ids, counts = {}, set(), Counter()
        with gzip.open(INPUT, 'rt', encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                record = row['source_record']
                mid = record.get('message_id')
                counts['messages'] += 1
                counts['role/' + str(record.get('role'))] += 1
                if not isinstance(mid, str) or not mid:
                    counts['messages_without_id'] += 1
                elif mid in records:
                    duplicate_ids.add(mid)
                    counts['duplicate_id_occurrences'] += 1
                else:
                    records[mid] = (row['source_row_index_zero_based'], record)

        candidates = OUT / 'assistant_paths.review.jsonl.gz'
        held = OUT / 'assistant_paths.hold.jsonl.gz'
        with gzip.open(candidates, 'wt', encoding='utf8') as good, gzip.open(held, 'wt', encoding='utf8') as hold:
            for mid, (source_row, leaf) in records.items():
                if leaf.get('role') != 'assistant':
                    continue
                counts['assistant_messages_considered'] += 1
                path, seen, reasons = [], set(), set()
                cursor = mid
                while cursor is not None:
                    if not isinstance(cursor, str) or not cursor:
                        reasons.add('invalid_parent_id')
                        break
                    if cursor in seen:
                        reasons.add('cycle')
                        break
                    if cursor in duplicate_ids:
                        reasons.add('duplicate_message_id')
                        break
                    if cursor not in records:
                        reasons.add('parent_not_in_source_train_file')
                        break
                    seen.add(cursor)
                    index, record = records[cursor]
                    path.append((index, record))
                    cursor = record.get('parent_id')
                path.reverse()
                if not path or path[0][1].get('role') != 'prompter':
                    reasons.add('root_not_prompter')
                for i, (_, record) in enumerate(path):
                    expected_role = 'prompter' if i % 2 == 0 else 'assistant'
                    if record.get('role') != expected_role:
                        reasons.add('nonalternating_roles')
                    if record.get('message_tree_id') != leaf.get('message_tree_id'):
                        reasons.add('tree_id_mismatch')
                    if record.get('deleted') is not False:
                        reasons.add('deleted_or_unknown_status_in_path')
                    if not isinstance(record.get('text'), str) or not record['text'].strip():
                        reasons.add('empty_or_invalid_text_in_path')
                if path and path[0][1].get('message_id') != leaf.get('message_tree_id'):
                    reasons.add('root_id_differs_from_tree_id')
                messages = []
                for index, record in path:
                    messages.append({
                        'source_row_index_zero_based': index,
                        'message_id': record.get('message_id'),
                        'parent_id': record.get('parent_id'),
                        'role': record.get('role'),
                        'text': record.get('text'),
                        'language_as_recorded': record.get('lang'),
                        'deleted': record.get('deleted'),
                        'source_review_result': record.get('review_result'),
                        'source_rank': record.get('rank'),
                        'synthetic': record.get('synthetic'),
                        'source_labels': record.get('labels'),
                    })
                result = {
                    'source_id': spec['repo'], 'source_revision': spec['revision'],
                    'source_path': spec['source_path'], 'source_sha256': spec['source_sha256'],
                    'source_split': 'train', 'source_tree_id': leaf.get('message_tree_id'),
                    'source_assistant_message_id': mid, 'source_assistant_row_index_zero_based': source_row,
                    'messages': messages, 'structural_hold_reasons': sorted(reasons),
                    'operation_hint': 'unassigned', 'semantic_status': 'not_reviewed',
                    'rights_status': 'not_cleared', 'privacy_status': 'not_reviewed',
                    'training_ready': False, 'usable_as_final_test': False,
                }
                target = hold if reasons else good
                target.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                counts['held' if reasons else 'review_paths'] += 1
                for reason in reasons:
                    counts['hold_reason/' + reason] += 1
        if counts['assistant_messages_considered'] != counts['review_paths'] + counts['held']:
            raise RuntimeError('assistant path accounting mismatch')
        manifest = {
            'status': 'structural_conversation_review_not_training_data',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.monotonic() - started, 1),
            'input_manifest_sha256': sha(INPUT_MANIFEST), 'input_review_sha256': sha(INPUT),
            'source': spec, 'counts': dict(counts),
            'outputs': [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in (candidates, held)],
            'script_sha256': sha(Path(__file__)),
            'limits': [
                'Only the source train message file is read; other OASST views can overlap it.',
                'Every assistant leaf has its complete parent chain only when available in this file; paths share messages.',
                'A structurally valid path is not proof of semantic quality, consent, rights, absence of personal data or independent samples.',
                'Paths containing deleted/unknown message status or unresolved structure are held; original messages are not modified.',
                'Source review, synthetic and annotation flags are preserved and are not independent quality judgments.',
                'No operation labels or training/test eligibility are assigned.',
            ],
        }
        write_json(OUT / 'manifest.json', manifest)
        write_json(OUT / 'status.json', {'status': 'complete', 'counts': dict(counts)})
        print(json.dumps(manifest, ensure_ascii=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
