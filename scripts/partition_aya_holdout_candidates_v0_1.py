#!/usr/bin/env python3
"""Index Aya candidates by exact prompt group and language; no references read."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_audits/natural_holdout_20261120'
SOURCE = BASE / 'aya_v0_1_candidates'
DEST = BASE / 'aya_partition_v0_1'
SEED = 'aya-partition-20261120-v1'
LANGUAGES = ('arb', 'eng', 'por', 'tel', 'tur', 'yor', 'zho')
CALIBRATION_PER_LANGUAGE = 10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(sid):
    return hashlib.sha256((SEED + '|' + sid).encode()).hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def write(path, rows):
    with path.open('x', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def main():
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    path = SOURCE / 'requests.jsonl.gz'
    if sha(path) != manifest['output_sha256']['requests.jsonl.gz']:
        raise ValueError('Aya request hash mismatch')
    with gzip.open(path, 'rt', encoding='utf8') as f:
        rows = list(map(json.loads, f))
    if len(rows) != manifest['valid_records'] or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('source count or IDs invalid')
    groups = defaultdict(list)
    for row in rows:
        if row['screen_status'] == 'no_match_candidate':
            groups[row['known_prompt_group_sha256']].append(row)
    unique, duplicates = [], []
    for key, members in groups.items():
        ordered = sorted(members, key=lambda x: (rank(x['sample_id']), x['sample_id']))
        if len({norm(x['input']) for x in ordered}) != 1:
            raise ValueError('normalized group digest collision')
        unique.append(ordered[0])
        duplicates.extend({'sample_id': x['sample_id'], 'group_sha256': key,
                           'kept_sample_id': ordered[0]['sample_id'],
                           'reason': 'duplicate_normalized_prompt_group'} for x in ordered[1:])
    calibration = set()
    for language in LANGUAGES:
        bucket = sorted((x for x in unique if x['source_language_code'] == language),
                        key=lambda x: (rank(x['sample_id']), x['sample_id']))
        if len(bucket) < CALIBRATION_PER_LANGUAGE:
            raise ValueError('insufficient group count for ' + language)
        calibration.update(x['sample_id'] for x in bucket[:CALIBRATION_PER_LANGUAGE])
    cal, protected = [], []
    for row in sorted(unique, key=lambda x: x['sample_id']):
        item = {'sample_id': row['sample_id'], 'source_language_code_as_declared': row['source_language_code'],
                'known_prompt_group_sha256': row['known_prompt_group_sha256'],
                'original_test_prompt_used_in_prior_aya_split_exclusion': True,
                'shorter_than_40_normalized_characters': len(norm(row['input'])) < 40,
                'semantic_review_status': 'not_reviewed', 'functional_label': None,
                'approved_test': False}
        (cal if row['sample_id'] in calibration else protected).append(item)
    DEST.mkdir(parents=True, exist_ok=False)
    write(DEST / 'calibration_ids.jsonl', cal)
    write(DEST / 'protected_candidate_ids.jsonl', protected)
    write(DEST / 'duplicate_group_exclusions.jsonl', duplicates)
    summary = {'status': 'indices_only_not_accepted_tests', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED, 'valid_source_records': len(rows), 'no_match_candidates_before_grouping': sum(len(g) for g in groups.values()),
        'unique_no_match_groups': len(unique), 'normalized_prompt_group_duplicate_rows': len(duplicates),
        'calibration_candidates': len(cal), 'protected_candidates': len(protected),
        'protected_by_declared_language': dict(Counter(x['source_language_code_as_declared'] for x in protected)),
        'protected_shorter_than_40_normalized_characters': sum(x['shorter_than_40_normalized_characters'] for x in protected),
        'source_manifest_sha256': sha(SOURCE / 'manifest.json'), 'script_sha256': sha(Path(__file__).resolve()),
        'output_sha256': {p.name: sha(p) for p in DEST.glob('*.jsonl')},
        'limitations': ['Upstream test inputs were previously used for exact train-exclusion; no claim of zero exposure.',
            'All entries are unreviewed and lack validated function labels and scoring contracts.',
            'Exact grouping cannot detect paraphrases, translations or source-document overlap.',
            'Short candidate inputs cannot use the source 40-character anchor check.',
            'Partition is file-based and not an access-control mechanism.',
            'Declared language and component rights require individual or specialist review.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('AYA_PARTITION_CREATED', json.dumps({'calibration': len(cal), 'protected': len(protected),
          'duplicate_group_rows': len(duplicates), 'by_language': summary['protected_by_declared_language']}), flush=True)


if __name__ == '__main__':
    main()
