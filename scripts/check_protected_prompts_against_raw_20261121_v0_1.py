#!/usr/bin/env python3
"""Check protected candidate prompts against indexed raw input fingerprints.

The script never prints or writes protected text or answers. Matches are
unverified grouping leads; the source files and splits are not changed.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import time
import traceback
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/data_audits/protected_prompts_vs_raw_20261121_v0_1'
GROUPS = ROOT / 'outputs/data_audits/raw_fingerprint_groups_20261121_v0_1'
SPECS = (
    ('ultrachat', ROOT / 'outputs/data_audits/natural_holdout_20261120/frozen_candidate_indices_v0_2',
     ROOT / 'data/processed/natural_function_holdout/v0.1_candidates'),
    ('aya', ROOT / 'outputs/data_audits/natural_holdout_20261120/aya_partition_v0_1',
     ROOT / 'data/processed/natural_function_holdout/aya_v0.1_candidates'),
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < 36 * 1024**3:
        raise RuntimeError('insufficient disk reserve')
    gm = json.loads((GROUPS / 'manifest.json').read_text(encoding='utf8'))
    db_path = GROUPS / gm['database_file']
    if sha(db_path) != gm['database_sha256']:
        raise RuntimeError('raw fingerprint database checksum mismatch')
    specs = []
    for name, partition, candidate in SPECS:
        pm = json.loads((partition / 'manifest.json').read_text(encoding='utf8'))
        cm = json.loads((candidate / 'manifest.json').read_text(encoding='utf8'))
        ids_path, req_path = partition / 'protected_candidate_ids.jsonl', candidate / 'requests.jsonl.gz'
        if sha(ids_path) != pm['output_sha256'][ids_path.name] or sha(req_path) != cm['output_sha256'][req_path.name]:
            raise RuntimeError('candidate input checksum mismatch: ' + name)
        ids = [json.loads(line)['sample_id'] for line in ids_path.read_text(encoding='utf8').splitlines()]
        if len(ids) != len(set(ids)) or len(ids) != pm['protected_candidates']:
            raise RuntimeError('duplicate or missing protected identifiers: ' + name)
        specs.append((name, ids_path, req_path, set(ids)))
    OUT.mkdir(parents=True)
    save(OUT / 'status.json', {'status': 'checking_prompts_without_publishing_text'})
    started = time.monotonic()
    try:
        db = sqlite3.connect('file:' + str(db_path) + '?mode=ro', uri=True)
        path = OUT / 'protected_raw_match_leads.jsonl.gz'
        summary, family_pairs = Counter(), Counter()
        with gzip.open(path, 'wt', encoding='utf8') as out:
            for name, ids_path, req_path, ids in specs:
                seen = set()
                with gzip.open(req_path, 'rt', encoding='utf8') as f:
                    for line in f:
                        row = json.loads(line)
                        sid = row['sample_id']
                        if sid not in ids:
                            continue
                        if sid in seen:
                            raise RuntimeError('duplicate request ID: ' + name)
                        seen.add(sid)
                        text = row.get('input')
                        if not isinstance(text, str):
                            summary[name + '/invalid_input'] += 1
                            continue
                        normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
                        if not normalized:
                            summary[name + '/empty_normalized_input'] += 1
                            continue
                        digest = hashlib.sha256(json.dumps([normalized], ensure_ascii=False, separators=(',', ':')).encode('utf8')).digest()
                        found = db.execute('''SELECT f.family, f.source_path, f.scope, h.row_index
                            FROM fingerprints h JOIN files f ON h.file_id=f.file_id
                            WHERE h.kind=1 AND h.digest=? ORDER BY f.family,f.source_path,h.row_index''', (digest,))
                        total = 0
                        for family, source_path, scope, row_index in found:
                            total += 1
                            family_pairs[name + '/' + family] += 1
                            out.write(json.dumps({'candidate_source': name, 'protected_sample_id': sid,
                                                  'protected_normalized_length': len(normalized),
                                                  'raw_family': family, 'raw_source_path': source_path,
                                                  'raw_scope': scope, 'raw_row_index_zero_based': row_index,
                                                  'match': 'exact_normalized_selected_input_lead'}, ensure_ascii=False) + '\n')
                        summary[name + '/candidates_processed'] += 1
                        summary[name + '/candidates_with_match'] += int(total > 0)
                        summary[name + '/matching_file_row_pairs'] += total
                        if len(normalized) < 40:
                            summary[name + '/shorter_than_40_normalized_characters'] += 1
                            summary[name + '/short_candidates_with_match'] += int(total > 0)
                if seen != ids:
                    raise RuntimeError('protected IDs missing from requests: ' + name + ': ' + str(len(ids - seen)))
        db.close()
        result = {'status': 'protected_prompt_exact_leads_not_test_clearance',
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-started, 1),
                  'counts': dict(summary), 'matching_file_rows_by_candidate_source_and_raw_family': dict(family_pairs),
                  'protected_sets': [{'name': name, 'protected_ids_sha256': sha(ids), 'requests_sha256': sha(req),
                                      'protected_candidate_ids': len(ids_set)} for name, ids, req, ids_set in specs],
                  'raw_group_manifest_sha256': sha(GROUPS / 'manifest.json'), 'raw_database_sha256': gm['database_sha256'],
                  'matches_file': path.name, 'matches_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
                  'limits': ['Only protected input prompts were machine-read; no protected answers are read or exposed.',
                             'This compares exact normalized whole prompt to selected raw input fields, not all candidate training views.',
                             'Multi-field raw inputs, alternate conversation histories, translations and paraphrases can escape this comparison.',
                             'A normalized prompt match can be a generic sentence and is not proof of identical tasks or training leakage.',
                             'Raw unsplit sources are included as review leads and are not treated as training data.',
                             'Results do not modify old builders or remove records; future builders must explicitly enforce appropriate group holds.',
                             'Prior prompt exposure and unknown pretraining exposure remain; no test set is approved.']}
        save(OUT / 'manifest.json', result)
        save(OUT / 'status.json', {'status': 'complete', 'counts': dict(summary)})
        print(json.dumps({'status': result['status'], 'counts': dict(summary), 'families': dict(family_pairs)}, ensure_ascii=False), flush=True)
    except Exception:
        save(OUT / 'status.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
