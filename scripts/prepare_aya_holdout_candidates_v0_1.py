#!/usr/bin/env python3
"""Prepare an unreviewed multilingual candidate pool from Aya's test split.

This never trains a model or treats source answers, keyword cues or non-matches
as gold. Aya test prompts were previously used for exact split exclusion.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import time
import unicodedata

try:
    import pyarrow.parquet as pq
except ImportError:
    cache = Path('/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
    if not cache.is_dir():
        raise
    sys.path.insert(0, str(cache))
    import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/aya_dataset'
DEST = ROOT / 'data/processed/natural_function_holdout/aya_v0.1_candidates'
STAGE = DEST.with_name(DEST.name + '.partial')
TEST_REL = 'data/test-00000-of-00001.parquet'
TRAIN_REL = 'data/train-00000-of-00001.parquet'
RESERVE = 35 * 1024**3
TRACE_CAP = 12
WIDTH = 40
HISTORY = [
    'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl',
    'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
    'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
    'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_train.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_train.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/known_candidate_train_prompt_review.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/unlinked_review_only.jsonl.gz',
]
SKIP = {'role', 'instruction', 'id', 'item_id', 'candidate_id', 'source_label', 'type',
        'language', 'operation', 'function_id', 'domain', 'task_type'}
CUES = {
    'produce': re.compile(r'(?i)\b(?:write|draft|translate|summari[sz]e|escreva|traduza|resuma|özetle)\b|撰写|翻译|總結|总结|生成'),
    'judge': re.compile(r'(?i)\b(?:check|verify|review|assess|evaluate|critique|avalie|verifique|değerlendir)\b|核对|核對|评估|評估|检查|檢查|判断|判斷'),
    'choose': re.compile(r'(?i)\b(?:choose|decide|select|recommend|which|escolha|escolher|recomende|seç)\b|选择|選擇|取舍|取捨|推荐|推薦|哪个|哪個'),
    'change': re.compile(r'(?i)\b(?:edit|revise|rewrite|modify|refactor|correct|edite|reescreva|corrija|düzenle|düzelt)\b|修改|编辑|編輯|改写|改寫|修订|修訂|纠正|糾正'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def exact(s):
    return hashlib.sha256(s.encode('utf8')).digest()


def anchors(s):
    if len(s) < WIDTH:
        return set()
    d = len(s) - WIDTH
    return {hashlib.blake2b(s[i:i + WIDTH].encode('utf8'), digest_size=8).digest()
            for i in {0, d // 4, d // 2, (3*d) // 4, d}}


def texts(value, prefix=''):
    if isinstance(value, str):
        if len(norm(value)) >= 10:
            yield prefix, value
    elif isinstance(value, list):
        for i, x in enumerate(value):
            yield from texts(x, f'{prefix}[{i}]')
    elif isinstance(value, dict):
        for k, x in value.items():
            if k not in SKIP:
                yield from texts(x, prefix + '.' + k)


def record_values(row, requests_only):
    keys = ('input', 'prompt', 'conversation', 'messages') if requests_only else (
        'input', 'target', 'reference', 'prompt', 'conversation', 'messages')
    for k in keys:
        if k in row:
            yield from texts(row[k], k)


def write_gz(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='\n') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('candidate destination or partial exists')
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * 1024**3:
        raise RuntimeError('insufficient reserve')
    meta = json.loads((RAW / 'SOURCE.json').read_text(encoding='utf8'))
    hashes = {x['path']: x['sha256'] for x in meta['files']}
    for rel in (TEST_REL, TRAIN_REL):
        if meta.get('status') != 'complete' or sha(RAW / rel) != hashes.get(rel):
            raise ValueError('Aya source hash/status mismatch: ' + rel)
    for rel in HISTORY:
        if not (ROOT / rel).is_file():
            raise FileNotFoundError('history source not found: ' + rel)
    ultraroot = ROOT / 'data/raw/ultrachat_200k'
    umeta = json.loads((ultraroot / 'SOURCE.json').read_text(encoding='utf8'))
    uhashes = {x['path']: x['sha256'] for x in umeta['files']}
    ultrapaths = sorted((ultraroot / 'data').glob('train_*.parquet')) + sorted((ultraroot / 'data').glob('test_sft-*.parquet'))
    if len(ultrapaths) != 7:
        raise ValueError('expected six UltraChat train partitions and test_sft')
    for path in ultrapaths:
        rel = str(path.relative_to(ultraroot))
        if sha(path) != uhashes.get(rel):
            raise ValueError('UltraChat source hash mismatch: ' + rel)
    feedback_root = ROOT / 'data/raw/ultrafeedback'
    feedback_meta = json.loads((feedback_root / 'SOURCE.json').read_text(encoding='utf8'))
    feedback_rel = 'data/train_prefs-00000-of-00001.parquet'
    feedback_path = feedback_root / feedback_rel
    if sha(feedback_path) != {x['path']: x['sha256'] for x in feedback_meta['files']}.get(feedback_rel):
        raise ValueError('UltraFeedback source hash mismatch')
    started = time.monotonic()
    rows, invalid, exact_index, anchor_index = [], [], defaultdict(list), defaultdict(list)
    for b in pq.ParquetFile(RAW / TEST_REL).iter_batches(batch_size=256):
        for source in b.to_pylist():
            source_row = len(rows) + len(invalid)
            prompt, target = source.get('inputs'), source.get('targets')
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(target, str) or not target.strip():
                invalid.append({'source_row_index': source_row, 'reason': 'missing_prompt_or_reference'})
                continue
            s = norm(prompt)
            item = {'sample_id': f'aya:test:{hashes[TEST_REL][:12]}:{source_row}',
                    'source_row_index': source_row, 'input': prompt, 'source_response': target,
                    'source_language': source.get('language'), 'source_language_code': source.get('language_code'),
                    'annotation_type': source.get('annotation_type'), 'known_prompt_group_sha256': exact(s).hex(),
                    'retrieval_cues': [k for k, pattern in CUES.items() if pattern.search(prompt)],
                    'traces': [], 'events': 0, 'types': set()}
            idx = len(rows)
            rows.append(item)
            exact_index[exact(s)].append(idx)
            for key in anchors(s):
                anchor_index[key].append(idx)
    stats, source_stats = Counter(), {}

    def compare(text, rel, position, field):
        s = norm(text)
        if len(s) < 10:
            return
        stats['history_texts_checked'] += 1
        matched = defaultdict(set)
        for idx in exact_index.get(exact(s), ()):
            if norm(rows[idx]['input']) == s:
                matched[idx].add('normalized_exact')
        for gram in anchors(s):
            for idx in anchor_index.get(gram, ()):
                matched[idx].add('five_positional_40char_anchor')
        for idx, kinds in matched.items():
            row = rows[idx]
            row['events'] += 1
            row['types'].update(kinds)
            if len(row['traces']) < TRACE_CAP:
                row['traces'].append({'source_file': rel, 'record_position': position,
                                      'field': field, 'match_types': sorted(kinds)})

    for rel in HISTORY:
        path = ROOT / rel
        count = 0
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf8') as f:
            for n, line in enumerate(f, 1):
                row = json.loads(line)
                count += 1
                for field, text in record_values(row, '/final_test/' in rel):
                    compare(text, rel, n, field)
        source_stats[rel] = {'sha256': sha(path), 'records': count}
        print('CHECKED_HISTORY', rel, count, flush=True)
        if shutil.disk_usage(ROOT).free < RESERVE:
            raise RuntimeError('disk reserve below 35 GiB')
    for path, cols in [(RAW / TRAIN_REL, ['inputs', 'targets']), (feedback_path, ['prompt'])] + [(p, ['prompt']) for p in ultrapaths]:
        rel = str(path.relative_to(ROOT))
        count = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=cols):
            for row in batch.to_pylist():
                for field in cols:
                    if isinstance(row.get(field), str):
                        compare(row[field], rel, count, field)
                count += 1
        source_stats[rel] = {'sha256': sha(path), 'records': count}
        print('CHECKED_SOURCE', rel, count, flush=True)
    counts = Counter()
    requests, responses, leads = [], [], []
    for row in rows:
        status = 'overlap_quarantine' if row['types'] else 'no_match_candidate'
        counts['records/' + status] += 1
        counts['declared_language/' + str(row['source_language_code'])] += 1
        counts['language_status/' + str(row['source_language_code']) + '/' + status] += 1
        counts['shorter_than_40_normalized_chars'] += int(len(norm(row['input'])) < WIDTH)
        counts['no_retrieval_cue'] += int(not row['retrieval_cues'])
        for cue in row['retrieval_cues']:
            counts['retrieval_cue/' + cue] += 1
        requests.append({k: row[k] for k in ('sample_id', 'source_row_index', 'input', 'source_language',
            'source_language_code', 'annotation_type', 'known_prompt_group_sha256', 'retrieval_cues')} | {
            'source': {'dataset_id': meta['repo'], 'revision': meta['revision'], 'source_file': TEST_REL,
                       'source_split': 'test', 'file_sha256': hashes[TEST_REL], 'declared_license': meta['license']},
            'screen_status': status, 'semantic_review_status': 'not_reviewed', 'functional_label': None,
            'prompt_previously_used_for_project_aya_train_exact_exclusion': True})
        responses.append({'sample_id': row['sample_id'], 'source_response': row['source_response'],
                          'reference_origin': 'upstream_human_annotated_according_to_card_not_verified',
                          'semantic_review_status': 'not_reviewed'})
        if row['types']:
            leads.append({'sample_id': row['sample_id'], 'match_types': sorted(row['types']),
                          'total_match_events': row['events'], 'saved_traces': row['traces'], 'trace_cap': TRACE_CAP})
    DEST.parent.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(exist_ok=False)
    for name, data in [('requests.jsonl.gz', requests), ('source_responses.jsonl.gz', responses),
                       ('overlap_leads.jsonl.gz', leads), ('invalid_source_rows.jsonl.gz', invalid)]:
        write_gz(STAGE / name, data)
    names = ('requests.jsonl.gz', 'source_responses.jsonl.gz', 'overlap_leads.jsonl.gz', 'invalid_source_rows.jsonl.gz')
    summary = {'status': 'unreviewed_multilingual_candidate_pool_not_final_test',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic() - started, 1),
        'source': {'repo': meta['repo'], 'revision': meta['revision'], 'path': str((RAW / TEST_REL).relative_to(ROOT)),
                   'sha256': hashes[TEST_REL], 'declared_license': meta['license'],
                   'rights_review': 'component_rights_and_privacy_not_independently_reviewed'},
        'source_records': pq.ParquetFile(RAW / TEST_REL).metadata.num_rows,
        'valid_records': len(rows), 'invalid_records': len(invalid),
        'unique_normalized_prompt_groups': len(exact_index),
        'counts': dict(sorted(counts.items())), 'history_texts_checked': stats['history_texts_checked'],
        'history_sources': source_stats, 'script_sha256': sha(Path(__file__).resolve()),
        'output_sha256': {name: sha(STAGE / name) for name in names},
        'matching': {'normalization': 'NFKC + casefold + whitespace collapse', 'exact': 'SHA256 plus text equality',
                     'anchors': 'intersection of up to five 40-character positional BLAKE2b-64 digests on each text',
                     'trace_cap': TRACE_CAP, 'historical_test_references_read': False},
        'limitations': [
            'Prior project code read all Aya test prompts to exclude exact matches from the Aya training pool.',
            'No-match is limited to named files/fields and five positional anchors; short prompts and paraphrases can escape detection.',
            '40-character shared strings can be generic, and hashed anchor collisions are not verified in this pass.',
            'Upstream human annotation and language fields do not establish semantic correctness.',
            'Keyword cues cover only a subset of languages, are overlapping and are not functional labels.',
            'No task, answer, expert language review, sensitive-content review or component rights have been approved.',
            'Model pretraining exposure and complete historical project exposure are unknown.',
        ]}
    with (STAGE / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    STAGE.rename(DEST)
    print('AYA_CANDIDATE_POOL_CREATED', json.dumps({'valid': len(rows), 'counts': summary['counts'],
          'history_texts_checked': stats['history_texts_checked']}), flush=True)


if __name__ == '__main__':
    main()
