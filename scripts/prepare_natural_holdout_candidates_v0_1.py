#!/usr/bin/env python3
"""Build a traceable, unreviewed source-test candidate pool with overlap leads.

No task labels, gold references, training records, or claims of independence are
created. This module only uses the source's existing first exchange.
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
    # Read-only use of the server's cached cp312 build, when available.
    cached = Path('/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
    if not cached.is_dir():
        raise
    sys.path.insert(0, str(cached))
    import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/ultrachat_200k'
SOURCE_REL = 'data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet'
DEST = ROOT / 'data/processed/natural_function_holdout/v0.1_candidates'
STAGE = DEST.with_name(DEST.name + '.partial')
RESERVE = 35 * 1024**3

# These are retrieval cues, not labels. Keep every source row regardless of cues.
CUES = {
    'produce': re.compile(r'(?i)\b(?:write|draft|compose|create|summari[sz]e|explain|translate|generate)\b|撰写|总结|摘要|翻译|生成'),
    'judge': re.compile(r'(?i)\b(?:check|verify|review|assess|evaluate|critique|validate|fact[ -]?check|identify errors)\b|核对|评估|审查|检查|判断'),
    'choose': re.compile(r'(?i)\b(?:choose|decide|select|recommend|prefer|which|best option|trade[ -]?off)\b|选择|取舍|推荐|哪个'),
    'change': re.compile(r'(?i)\b(?:edit|revise|rewrite|modify|refactor|patch|proofread|correct|update)\b|修改|编辑|改写|修订|纠正'),
}
HISTORY = [
    'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl',
    'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
    'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
    'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_train.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_train.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/known_candidate_train_prompt_review.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/unlinked_review_only.jsonl.gz',
]
SKIP = {'role', 'instruction', 'id', 'item_id', 'candidate_id', 'source_label', 'type',
        'language', 'operation', 'function_id', 'domain', 'task_type'}
TRACE_CAP = 12


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def exact(s):
    return hashlib.sha256(s.encode('utf8')).hexdigest()


def anchors(normalized):
    words = normalized.split()
    if len(words) < 13:
        return set()
    d = len(words) - 13
    points = {0, d // 4, d // 2, (3 * d) // 4, d}
    return {hashlib.blake2b(' '.join(words[i:i + 13]).encode('utf8'), digest_size=8).hexdigest()
            for i in points}


def texts(value, prefix=''):
    if isinstance(value, str):
        if len(norm(value)) >= 20:
            yield prefix, value
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from texts(child, f'{prefix}[{i}]')
    elif isinstance(value, dict):
        for key, child in value.items():
            if key not in SKIP:
                yield from texts(child, prefix + '.' + key)


def write_jsonl_gz(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='\n') as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def write_json(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')


def history_jsonl():
    for rel in HISTORY:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError('history input missing: ' + rel)
        yield rel, path


def record_values(row, requests_only):
    # Never read historical final-test references or expected outputs.
    keys = ('input', 'prompt', 'conversation', 'messages') if requests_only else (
        'input', 'target', 'reference', 'prompt', 'conversation', 'messages')
    for key in keys:
        if key in row:
            yield from texts(row[key], key)


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('candidate destination or partial already exists')
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * 1024**3:
        raise RuntimeError('insufficient disk reserve')
    source_meta = json.loads((RAW / 'SOURCE.json').read_text(encoding='utf8'))
    source_file = RAW / SOURCE_REL
    known = {x['path']: x['sha256'] for x in source_meta['files']}
    source_sha = file_sha(source_file)
    if source_meta.get('status') != 'complete' or source_sha != known.get(SOURCE_REL):
        raise ValueError('source status or hash mismatch')
    history = list(history_jsonl())
    parquet_train = sorted((RAW / 'data').glob('train_*.parquet'))
    if len(parquet_train) != 6:
        raise ValueError('expected six source train partitions')
    for path in parquet_train:
        if file_sha(path) != known.get(str(path.relative_to(RAW))):
            raise ValueError('source training partition checksum mismatch: ' + path.name)
    ultra_root = ROOT / 'data/raw/ultrafeedback'
    ultra_meta = json.loads((ultra_root / 'SOURCE.json').read_text(encoding='utf8'))
    ultra_rel = 'data/train_prefs-00000-of-00001.parquet'
    ultra_path = ultra_root / ultra_rel
    if file_sha(ultra_path) != {x['path']: x['sha256'] for x in ultra_meta['files']}.get(ultra_rel):
        raise ValueError('UltraFeedback training prompt checksum mismatch')

    started = time.monotonic()
    candidates, invalid = [], []
    exact_index, anchor_index = defaultdict(list), defaultdict(list)
    row_number = -1
    for batch in pq.ParquetFile(source_file).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            row_number += 1
            messages = row.get('messages')
            if (not isinstance(messages, list) or len(messages) < 2
                or messages[0].get('role') != 'user' or messages[1].get('role') != 'assistant'
                or not isinstance(messages[0].get('content'), str) or not messages[0]['content'].strip()
                or not isinstance(messages[1].get('content'), str) or not messages[1]['content'].strip()):
                invalid.append({'source_row_index': row_number, 'reason': 'missing_valid_first_exchange'})
                continue
            prompt = messages[0]['content']
            n = norm(prompt)
            prompt_id = row.get('prompt_id')
            candidate = {'sample_id': f'ultrachat:test_sft:{source_sha[:12]}:{row_number}',
                         'source_prompt_id': prompt_id, 'source_row_index': row_number,
                         'input': prompt, 'source_response': messages[1]['content'],
                         'prompt_matches_source_field': norm(row.get('prompt') or '') == n,
                         'known_prompt_group_sha256': exact(n),
                         'retrieval_cues': [name for name, regex in CUES.items() if regex.search(prompt)],
                         'matches': [], 'total_match_events': 0, 'match_types': set()}
            idx = len(candidates)
            candidates.append(candidate)
            exact_index[exact(n)].append(idx)
            for key in anchors(n):
                anchor_index[key].append(idx)

    stats = Counter()
    source_stats = {}
    def compare(text, rel, position, field):
        n = norm(text)
        if len(n) < 20:
            return
        stats['history_texts_checked'] += 1
        matched = defaultdict(set)
        for idx in exact_index.get(exact(n), ()):
            matched[idx].add('normalized_exact')
        for anchor in anchors(n):
            for idx in anchor_index.get(anchor, ()):
                matched[idx].add('positional_13word_anchor')
        for idx, kinds in matched.items():
            item = candidates[idx]
            item['total_match_events'] += 1
            item['match_types'].update(kinds)
            if len(item['matches']) < TRACE_CAP:
                item['matches'].append({'source_file': rel, 'record_position': position,
                                        'field': field, 'match_types': sorted(kinds)})

    for rel, path in history:
        count = 0
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf8') as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                count += 1
                for field, value in record_values(row, '/final_test/' in rel):
                    compare(value, rel, line_number, field)
        source_stats[rel] = {'sha256': file_sha(path), 'records': count}
        print('HISTORY_CHECKED', rel, count, flush=True)
        if shutil.disk_usage(ROOT).free < RESERVE:
            raise RuntimeError('disk reserve below 35 GiB')
    for path in parquet_train + [ultra_path]:
        rel = str(path.relative_to(ROOT))
        count = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=['prompt']):
            for row in batch.to_pylist():
                if isinstance(row.get('prompt'), str):
                    compare(row['prompt'], rel, count, 'prompt')
                count += 1
        source_stats[rel] = {'sha256': file_sha(path), 'records': count}
        print('SOURCE_TRAIN_CHECKED', rel, count, flush=True)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(exist_ok=False)
    counts = Counter()
    requests, references, matches = [], [], []
    for item in candidates:
        status = 'overlap_quarantine' if item['match_types'] else 'no_match_candidate'
        counts['records/' + status] += 1
        counts['source_prompt_field_mismatch'] += int(not item['prompt_matches_source_field'])
        counts['no_retrieval_cues'] += int(not item['retrieval_cues'])
        for cue in item['retrieval_cues']:
            counts['retrieval_cue/' + cue] += 1
            counts['retrieval_cue_status/' + cue + '/' + status] += 1
        request = {k: item[k] for k in ('sample_id', 'source_prompt_id', 'source_row_index',
                   'input', 'known_prompt_group_sha256', 'retrieval_cues', 'prompt_matches_source_field')}
        request.update({'source': {'dataset_id': source_meta['repo'], 'revision': source_meta['revision'],
                                   'source_file': SOURCE_REL, 'source_split': 'test_sft',
                                   'file_sha256': source_sha, 'declared_license': source_meta['license']},
                        'screen_status': status, 'semantic_review_status': 'not_reviewed',
                        'functional_label': None})
        requests.append(request)
        references.append({'sample_id': item['sample_id'], 'source_response': item['source_response'],
                           'reference_origin': 'upstream_model_generated_not_verified',
                           'semantic_review_status': 'not_reviewed'})
        if item['match_types']:
            matches.append({'sample_id': item['sample_id'], 'match_types': sorted(item['match_types']),
                            'total_match_events': item['total_match_events'],
                            'saved_traces': item['matches'], 'trace_cap': TRACE_CAP})
    for name, rows in [('requests.jsonl.gz', requests), ('source_responses.jsonl.gz', references),
                       ('overlap_leads.jsonl.gz', matches), ('invalid_source_rows.jsonl.gz', invalid)]:
        write_jsonl_gz(STAGE / name, rows)
    output_names = ('requests.jsonl.gz', 'source_responses.jsonl.gz', 'overlap_leads.jsonl.gz', 'invalid_source_rows.jsonl.gz')
    summary = {'status': 'unreviewed_candidate_pool_not_final_test',
               'created_utc': datetime.now(timezone.utc).isoformat(),
               'elapsed_seconds': round(time.monotonic() - started, 1),
               'source': {'repo': source_meta['repo'], 'revision': source_meta['revision'],
                          'path': str(source_file.relative_to(ROOT)), 'sha256': source_sha,
                          'license_declared': source_meta['license'], 'rights_review': 'not_independently_reviewed'},
               'input_source_records': pq.ParquetFile(source_file).metadata.num_rows,
               'valid_first_exchange_records': len(candidates), 'invalid_source_records': len(invalid),
               'unique_normalized_prompt_groups': len(exact_index),
               'counts': dict(sorted(counts.items())),
               'history_texts_checked': stats['history_texts_checked'], 'history_sources': source_stats,
               'output_sha256': {name: file_sha(STAGE / name) for name in output_names},
               'script_sha256': file_sha(Path(__file__).resolve()),
               'limitations': ['All rows are unreviewed, model-generated source responses, not gold.',
                   'Cues are overlapping keyword retrieval only, not functional labels.',
                   'No-match means only that listed files did not match the selected exact or five positional 13-word anchors.',
                   'Paraphrase, translation, other positions, unseen histories and base-model pretraining can still overlap.',
                   'Some anchor matches may reflect common wording rather than shared material.',
                   'No task, answer, language, risk or license has been independently validated.',
                   'Historical final-test requests were checked; final-test references were not read.']}
    write_json(STAGE / 'manifest.json', summary)
    STAGE.rename(DEST)
    print('CANDIDATE_POOL_CREATED', json.dumps({'records': len(candidates), 'counts': summary['counts'],
          'history_texts_checked': summary['history_texts_checked'], 'elapsed_seconds': summary['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
