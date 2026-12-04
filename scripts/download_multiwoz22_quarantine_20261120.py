#!/usr/bin/env python3
"""Download pinned MultiWOZ 2.2 dialogues and DB as unreviewed source data."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, shutil, urllib.parse, urllib.request

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DEST = ROOT / 'data/raw/multiwoz22_quarantine_20261120_v0_1'
REVISION = 'fe0c8e65cfcd8462bd33c86e35f21addc84ca82b'
BASE = 'https://raw.githubusercontent.com/budzianowski/multiwoz/' + REVISION + '/'
RESERVE = 35 * 1024**3
FILES = [
    ('LICENSE', 1086, '112676056d81319c99d2ecac0ef8031acba32070'),
    ('data/MultiWOZ_2.2/README.md', 7230, '1e78846af6b9bce251d025e229be66ed21564379'),
    ('data/MultiWOZ_2.2/schema.json', 18123, '73776eb237d964f08dfc825a0239ce6d9856b80f'),
    ('db/hotel_db.json', 18241, '438601caef140ed7b6b441365bf09055ae33e0ed'),
    ('db/restaurant_db.json', 56391, '58ed562b1f87aba62d9e40fa5c909e1ff470a6f2'),
    ('db/attraction_db.json', 35731, '4f5fbc75aea1cb2d41c8da641b8f7baef49f08ad'),
    ('data/MultiWOZ_2.2/test/dialogues_001.json', 11781808, 'fd420005cc9dc259892f541b001d9d48608bd38d'),
    ('data/MultiWOZ_2.2/test/dialogues_002.json', 10771758, '8ce97bc17acc3d1105d92d8d936520b8c93892ba'),
]

def download(name, size, expected_blob):
    target = DEST / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    if target.exists() or partial.exists(): raise FileExistsError(str(target))
    if shutil.disk_usage(ROOT).free - size < RESERVE: raise RuntimeError('disk reserve unavailable')
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(('blob ' + str(size) + '\0').encode('ascii'))
    received = 0
    url = BASE + urllib.parse.quote(name, safe='/')
    request = urllib.request.Request(url, headers={'User-Agent':'function-dataset-audit/1'})
    with urllib.request.urlopen(request, timeout=75) as response:
        with partial.open('xb') as out:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                if shutil.disk_usage(ROOT).free - len(block) < RESERVE: raise RuntimeError('disk reserve unavailable')
                out.write(block); sha256.update(block); blob.update(block); received += len(block)
    if received != size or blob.hexdigest() != expected_blob:
        raise ValueError(f'Git blob mismatch or incomplete content for {name}')
    os.link(partial, target); partial.unlink()
    return {'file':name, 'bytes':received, 'sha256':sha256.hexdigest(),
            'git_blob_sha1':expected_blob, 'url':url, 'status':'verified_git_blob_unreviewed'}

def main():
    if DEST.exists(): raise FileExistsError('destination exists')
    if shutil.disk_usage(ROOT).free < RESERVE + sum(x[1] for x in FILES): raise RuntimeError('disk reserve unavailable')
    DEST.mkdir(parents=True, exist_ok=False, mode=0o700)
    files = []
    for name, size, blob in FILES:
        try:
            entry = download(name, size, blob)
            print('DOWNLOADED', name, entry['bytes'], flush=True)
        except Exception as exc:
            entry = {'file':name, 'status':'failed_partial_retained', 'error':type(exc).__name__ + ': ' + str(exc)[:300]}
            print('ERROR', name, entry['error'], flush=True)
        files.append(entry)
    m = {'created_utc':datetime.now(timezone.utc).isoformat(), 'status':'raw_quarantine_not_a_test',
         'repository':'https://github.com/budzianowski/multiwoz', 'revision':REVISION,
         'repository_license':'MIT root license; dataset and component rights still require review',
         'other_license_lead':'Hugging Face pfb30/multi_woz_v22 dataset card states Apache-2.0; applicability to underlying original content requires clarification',
         'files':files, 'free_gib_after':round(shutil.disk_usage(ROOT).free / 2**30,3),
         'warnings':['Task-oriented collected dialogues are not proof of actual customer use or correctness of annotations.',
           'Database entities may be outdated, incorrect, repeated across splits or contain personal/contact details.',
           'Upstream test is not proof of independence from this project or base-model pretraining.',
           'All candidate construction, real decision requirements, rights, privacy and group isolation remain pending.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(m, f, ensure_ascii=False, indent=2, sort_keys=True); f.write('\n')
    print('MANIFEST', str(DEST / 'manifest.json'), flush=True)

if __name__ == '__main__': main()
