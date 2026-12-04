#!/usr/bin/env python3
"""Retry pinned WikiEdits downloads using verified, bounded byte ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, shutil, urllib.parse, urllib.request

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DEST = ROOT / 'data/raw/wikiedits_multigec_quarantine_20261120_v0_2_ranges'
REVISION = 'e97c87e8caa49c12999cdf498252406a2115eae2'
REPO = 'lang-uk/WikiEdits-MultiGEC'
RESERVE = 35 * 1024**3
CHUNK = 512 * 1024
WORKERS = 8
FILES = [
    ('wikiedits_multi_gec.parquet', 18462282, 'eddfa760c48d4c248709a6e7e842eb87d1fee426956c50baf4c56912be10029b'),
    ('wikiedits_multi_gec_metadata.parquet', 58780548, '632ef0fc3663c69e70b4969212f8c615cbb6454fecef31f773c67e9ebeda46ee'),
    ('wikiedits_uk_annotations.parquet', 1300709, '91d734d939d778029ac9c118276264a2aa66a33463d3aebf0a7c6d4cc815a586'),
]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def one(name, size, expected_sha):
    url = 'https://hf-mirror.com/datasets/' + REPO + '/resolve/' + REVISION + '/' + urllib.parse.quote(name, safe='/')
    chunks = DEST / (name + '.parts')
    chunks.mkdir(exist_ok=False)
    spans = [(i, start, min(start + CHUNK, size) - 1) for i, start in enumerate(range(0, size, CHUNK))]
    def fetch(span):
        i, start, end = span
        part = chunks / f'{i:06d}.part'
        last = None
        for _ in range(3):
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'function-dataset-audit/1',
                    'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=45) as r:
                    expected_range = f'bytes {start}-{end}/{size}'
                    if r.status != 206 or r.headers.get('Content-Range') != expected_range:
                        raise ValueError('unexpected range response')
                    data = r.read(end - start + 2)
                if len(data) != end - start + 1: raise ValueError('incomplete range')
                if shutil.disk_usage(ROOT).free - len(data) < RESERVE: raise RuntimeError('disk reserve unavailable')
                with part.open('xb') as f: f.write(data)
                return i
            except Exception as exc:
                last = type(exc).__name__ + ': ' + str(exc)[:160]
        raise RuntimeError(f'range {start}-{end} failed: {last}')
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, span) for span in spans]
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 16 == 0 or completed == len(spans):
                print('RANGES', name, completed, '/', len(spans), flush=True)
    partial = DEST / (name + '.partial')
    with partial.open('xb') as out:
        for i, _, _ in spans:
            with (chunks / f'{i:06d}.part').open('rb') as f:
                shutil.copyfileobj(f, out, 1024 * 1024)
    if partial.stat().st_size != size or digest(partial) != expected_sha:
        raise ValueError('assembled size or upstream LFS SHA256 mismatch')
    final = DEST / name
    os.link(partial, final)
    partial.unlink()
    # Remove only the now-verified parts created by this invocation.
    for i, _, _ in spans: (chunks / f'{i:06d}.part').unlink()
    chunks.rmdir()
    return {'file': name, 'bytes': size, 'sha256': expected_sha, 'status': 'verified_upstream_lfs_sha256'}

def main():
    if DEST.exists(): raise FileExistsError('destination exists')
    # Reserve for parts plus assembled copy, in addition to existing data.
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * max(size for _, size, _ in FILES):
        raise RuntimeError('disk reserve unavailable')
    DEST.mkdir(parents=True, exist_ok=False, mode=0o700)
    items = []
    for name, size, sha in FILES:
        try:
            item = one(name, size, sha)
        except Exception as exc:
            item = {'file': name, 'status': 'failed_parts_retained',
                    'error': type(exc).__name__ + ': ' + str(exc)[:300]}
            print('ERROR', name, item['error'], flush=True)
        items.append(item)
    m = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'raw_quarantine_unreviewed',
         'source': REPO, 'revision': REVISION, 'dataset_card_declared_license': 'MIT',
         'constituent_rights': 'Wikipedia source rights, attribution and share-alike obligations pending',
         'previous_attempt': 'data/raw/wikiedits_multigec_quarantine_20261120_v0_1',
         'range_bytes': CHUNK, 'workers': WORKERS, 'items': items,
         'free_gib_after': round(shutil.disk_usage(ROOT).free / 2**30, 3),
         'warnings': ['Source revisions are not confirmed correct or validated tasks.',
                      'No evidence of test independence; article grouping and historical overlap checks pending.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(m, f, ensure_ascii=False, indent=2, sort_keys=True); f.write('\n')
    print('MANIFEST', str(DEST / 'manifest.json'), flush=True)

if __name__ == '__main__': main()
