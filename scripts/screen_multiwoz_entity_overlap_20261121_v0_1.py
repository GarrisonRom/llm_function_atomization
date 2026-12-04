#!/usr/bin/env python3
"""Screen exact DB entity names shared by calibration and protected dialogues.

This reads protected dialogue utterances only to look for known name strings;
it emits identifiers and hashed entity names, not dialogue content or answers.
It cannot detect aliases or semantic duplicates and does not establish independence.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'tmp/multiwoz_local_ranges_20261120_v0_2'
DB = ROOT / 'tmp/multiwoz_db_20261121_v0_1'
PART = ROOT / 'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
DEST = ROOT / 'outputs/data_audits/multiwoz22_entity_overlap_screen_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('screen output exists')
    pm = json.loads((PART / 'manifest.json').read_text(encoding='utf8'))
    dm = json.loads((DB / 'manifest.json').read_text(encoding='utf8'))
    for name in ('calibration_index.jsonl.gz','protected_index.jsonl.gz'):
        if sha(PART / name) != pm['files_sha256'][name]:
            raise ValueError('partition checksum mismatch')
    indices = read_gz(PART / 'calibration_index.jsonl.gz') + read_gz(PART / 'protected_index.jsonl.gz')
    by_id = {r['dialogue_id']: r for r in indices}
    if len(by_id) != len(indices):
        raise ValueError('duplicate partition ID')
    terms = set()
    for entry in dm['files']:
        path = DB / entry['file']
        if entry['status'] != 'verified_unreviewed' or sha(path) != entry['sha256']:
            raise ValueError('database checksum mismatch')
        for row in json.loads(path.read_text(encoding='utf8')):
            name = norm(str(row.get('name') or ''))
            if len(name) >= 5:
                terms.add(name)
    # One regex with longest terms first; boundaries prevent matching substrings
    # inside other words. Exact normalized names only, so aliases can be missed.
    regex = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(x) for x in sorted(terms, key=lambda x: (-len(x),x))) + r')(?!\w)')
    matches = {}
    for file, metadata in pm['source_files'].items():
        path = RAW / file
        if sha(path) != metadata['sha256']:
            raise ValueError('source checksum mismatch')
        for dialogue in json.loads(path.read_text(encoding='utf8')):
            did = dialogue['dialogue_id']
            if did not in by_id:
                raise ValueError('source dialogue outside partition')
            found = set()
            for turn in dialogue['turns']:
                text = norm(str(turn.get('utterance') or ''))
                found.update(m.group(0) for m in regex.finditer(text))
            matches[did] = found
    if set(matches) != set(by_id):
        raise ValueError('partition/source ID mismatch')
    cal_terms = set().union(*(matches[x['dialogue_id']] for x in indices if x['partition'] == 'calibration'))
    protect_terms = set().union(*(matches[x['dialogue_id']] for x in indices if x['partition'] == 'protected_candidate'))
    shared = cal_terms & protect_terms
    screen = []
    for row in indices:
        if row['partition'] != 'protected_candidate':
            continue
        hit = matches[row['dialogue_id']] & shared
        screen.append({'dialogue_id':row['dialogue_id'], 'source_file':row['source_file'],
                       'source_array_index_0based':row['source_array_index_0based'],
                       'entity_overlap_status':'shared_exact_entity_name_quarantine' if hit else 'no_shared_exact_entity_match',
                       'shared_entity_name_sha256':sorted(hashlib.sha256(x.encode('utf8')).hexdigest() for x in hit)})
    STAGE.mkdir(parents=True, exist_ok=False)
    output = STAGE / 'protected_entity_screen_index.jsonl'
    with output.open('x', encoding='utf8') as f:
        for row in sorted(screen, key=lambda x:x['dialogue_id']):
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'limited_entity_overlap_screen_not_independence_established',
        'counts':{'database_normalized_distinct_names':len(terms), 'shared_exact_entity_names':len(shared),
                  **dict(Counter(r['entity_overlap_status'] for r in screen))},
        'protected_utterance_access':'Only exact normalized database entity names were matched in every USER and SYSTEM utterance; no protected utterance, task reference or derived summary is saved.',
        'normalization':'NFKC, casefold, whitespace collapse; whole word boundaries; names of length >=5; longest alternatives first',
        'partition_manifest_sha256':sha(PART / 'manifest.json'), 'db_manifest_sha256':sha(DB / 'manifest.json'),
        'script_sha256':sha(Path(__file__)), 'output_sha256':sha(output),
        'caveats':['Shared named entity is a leakage risk, not proof of duplicate tasks or invalidity.',
                   'No shared exact-name match is not proof of no aliases, shared task, goal, paraphrase, translation or cross-source/history overlap.',
                   'Greedy longest-match regex can miss a shorter nested name; no protected source answer was reviewed.',
                   'Protected utterances have undergone this limited automated inspection; this access must be disclosed in any future test report.']}
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True); f.write('\n')
    STAGE.rename(DEST)
    print(json.dumps(manifest['counts'],ensure_ascii=False))


if __name__ == '__main__':
    main()
