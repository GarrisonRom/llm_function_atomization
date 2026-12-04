#!/usr/bin/env python3
"""Fetch a pinned, real-edit source as quarantined raw data, not as gold tasks."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, shutil, urllib.error, urllib.parse, urllib.request

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DEST = ROOT / 'data/raw/wikiedits_multigec_quarantine_20261120_v0_1'
REVISION = 'e97c87e8caa49c12999cdf498252406a2115eae2'
REPOSITORY = 'lang-uk/WikiEdits-MultiGEC'
RESERVE = 35 * 1024**3
FILES = [
    ('README.md', None, 4494),
    ('wikiedits_multi_gec.parquet', 'eddfa760c48d4c248709a6e7e842eb87d1fee426956c50baf4c56912be10029b', 18462282),
    ('wikiedits_multi_gec_metadata.parquet', '632ef0fc3663c69e70b4969212f8c615cbb6454fecef31f773c67e9ebeda46ee', 58780548),
    ('wikiedits_uk_annotations.parquet', '91d734d939d778029ac9c118276264a2aa66a33463d3aebf0a7c6d4cc815a586', 1300709),
]

def download(name, expected_sha, expected_size):
    final = DEST / name
    partial = DEST / (name + '.partial')
    if final.exists() or partial.exists():
        raise FileExistsError('refuse to overwrite ' + str(final))
    if shutil.disk_usage(ROOT).free - expected_size < RESERVE:
        raise RuntimeError('disk reserve would be violated')
    url = ('https://hf-mirror.com/datasets/' + REPOSITORY + '/resolve/' + REVISION + '/' +
           urllib.parse.quote(name, safe='/'))
    req = urllib.request.Request(url, headers={'User-Agent': 'function-dataset-audit/1'})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(req, timeout=90) as response:
        with partial.open('xb') as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                if shutil.disk_usage(ROOT).free - len(block) < RESERVE:
                    raise RuntimeError('disk reserve would be violated mid-download')
                out.write(block)
                digest.update(block)
                size += len(block)
    observed = digest.hexdigest()
    if size != expected_size:
        raise ValueError(f'size mismatch {name}: {size} != {expected_size}')
    if expected_sha is not None and observed != expected_sha:
        raise ValueError('LFS SHA256 mismatch for ' + name)
    os.link(partial, final)
    partial.unlink()
    return {'name': name, 'bytes': size, 'sha256': observed, 'upstream_lfs_sha256': expected_sha,
            'integrity': 'matches_upstream_lfs_sha256' if expected_sha else 'pinned_revision_and_size_only',
            'url': url, 'status': 'downloaded_unreviewed'}

def main():
    if DEST.exists():
        raise FileExistsError('destination exists')
    if shutil.disk_usage(ROOT).free < RESERVE + sum(x[2] for x in FILES):
        raise RuntimeError('disk reserve unavailable')
    DEST.mkdir(parents=True, exist_ok=False, mode=0o700)
    result = []
    for name, sha, size in FILES:
        try:
            item = download(name, sha, size)
            print('DOWNLOADED', name, item['bytes'], flush=True)
        except Exception as exc:
            item = {'name': name, 'status': 'download_failed',
                    'error': type(exc).__name__ + ': ' + str(exc)[:300]}
            print('ERROR', name, item['error'], flush=True)
        result.append(item)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
      'status': 'quarantined_raw_no_claim_of_semantic_quality_or_independence',
      'source': REPOSITORY, 'revision': REVISION,
      'dataset_card_declared_license': 'MIT',
      'constituent_rights': 'Wikipedia-derived text: version-specific rights and attribution/share-alike requirements pending; MIT card alone is insufficient.',
      'files': result, 'free_gib_after': round(shutil.disk_usage(ROOT).free / 2**30, 3),
      'warnings': ['Human Wikipedia revisions do not prove correction validity or represent user edit requests.',
                   'All source records are unreviewed, not training/test examples or gold references.',
                   'Protect article/revision groups and screen against project history before any test use.',
                   'The upstream card describes Wikipedia-derived GEC examples and gives page URLs in metadata.',
                   'Do not execute dataset code.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8') as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write('\n')
    print('MANIFEST', str(DEST / 'manifest.json'), flush=True)

if __name__ == '__main__':
    main()
