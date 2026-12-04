#!/usr/bin/env python3
"""Download pinned source files to a new quarantine directory on the project server.

Raw files are not evaluation-ready; licenses of constituents, references, project
overlap and task fitness need separate review. Does not execute dataset code.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DEST = ROOT / 'data/raw/process_source_quarantine_20261120_v0_1'
RESERVE_BYTES = 35 * 1024**3
SOURCES = [
    {'id':'rungalileo/ragbench', 'revision':'97808f3e5fd16ede40bbff6c2949af8139b2eb7b',
     'declared_license':'cc-by-4.0', 'local':'ragbench',
     'files':['README.md'] + [f'{c}/{s}-00000-of-00001.parquet'
          for c in ('cuad','emanual','expertqa','hagrid')
          for s in ('train','validation','test')]},
    {'id':'SWE-bench/SWE-bench_Verified', 'revision':'78f471bf655a3137b2e8a75af1501690ec009ec3',
     'declared_license':None, 'local':'swe_bench_verified',
     'files':['README.md','data/test-00000-of-00001.parquet']},
    {'id':'PatronusAI/financebench', 'revision':'e04404e3a97f69f79c14d42f24981aa1c9c3bcd18',
     'declared_license':'cc-by-nc-4.0', 'local':'financebench',
     'files':['README.md','financebench_merged.jsonl']},
]

def download(src, relative):
    target = DEST / src['local'] / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    if target.exists() or partial.exists():
        raise FileExistsError('refusing to overwrite ' + str(target))
    url = ('https://hf-mirror.com/datasets/' + src['id'] + '/resolve/' +
           src['revision'] + '/' + urllib.parse.quote(relative, safe='/'))
    req = urllib.request.Request(url, headers={'User-Agent':'functional-atomization-audit/1'})
    h, size = hashlib.sha256(), 0
    with urllib.request.urlopen(req, timeout=45) as response:
        length = response.headers.get('Content-Length')
        if length and shutil.disk_usage(ROOT).free - int(length) < RESERVE_BYTES:
            raise RuntimeError('disk reserve would be violated')
        with partial.open('xb') as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                if shutil.disk_usage(ROOT).free - len(block) < RESERVE_BYTES:
                    raise RuntimeError('disk reserve would be violated mid-download')
                out.write(block)
                h.update(block)
                size += len(block)
        if length and size != int(length):
            raise RuntimeError(f'incomplete download: {size} != {length}')
    # Hard-link creates the final name only if absent; the partial is our own file.
    os.link(partial, target)
    partial.unlink()
    return {'file':relative, 'sha256':h.hexdigest(), 'bytes':size, 'url':url,
            'status':'downloaded_unreviewed'}

def main():
    if shutil.disk_usage(ROOT).free < RESERVE_BYTES:
        raise RuntimeError('disk reserve unavailable')
    DEST.mkdir(parents=True, exist_ok=False)
    manifest = {'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'quarantined_raw_unreviewed', 'sources':[],
      'warnings':['license is an upstream dataset-card claim, not verification of constituent rights',
        'test references must remain separate from method and scoring-contract design',
        'source partition is not proof of project independence',
        'SWE-bench data-card license was not declared; usage and repository rights pending']}
    for src in SOURCES:
        result = {k:v for k,v in src.items() if k != 'files'}
        result['files'] = []
        for f in src['files']:
            try:
                entry = download(src,f)
                print('DOWNLOADED',src['id'],f,entry['bytes'],flush=True)
            except Exception as exc:
                entry = {'file':f,'status':'download_failed',
                         'error':type(exc).__name__ + ': ' + str(exc)[:300]}
                print('ERROR',src['id'],f,entry['error'],flush=True)
            result['files'].append(entry)
        manifest['sources'].append(result)
    manifest['free_gib_after'] = round(shutil.disk_usage(ROOT).free / 2**30, 3)
    with (DEST/'manifest.json').open('x', encoding='utf8') as out:
        json.dump(manifest,out,ensure_ascii=False,indent=2,sort_keys=True)
        out.write('\n')
    print('MANIFEST',str(DEST/'manifest.json'),flush=True)

if __name__ == '__main__':
    main()
