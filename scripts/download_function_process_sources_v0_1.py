#!/usr/bin/env python3
"""Download fixed-revision source files for cross-content function research.

Only files explicitly listed in the config are fetched. No labels are generated,
no test splits are requested, and raw downloads are not treated as reviewed data.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path.cwd()
CONFIG = ROOT / 'configs/data/function_process_external_sources_v0_1.json'
RUN = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/function_process_source_download_v0_1'
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def put_json(path, data):
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}.{threading.get_ident()}')
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(tmp, path)


def request(url, timeout=45):
    return urlopen(Request(url, headers={'User-Agent': 'functional-process-research/0.1'}), timeout=timeout)


def download(source, relative, tree, cfg, status):
    src_id = source['id']
    dest_root = ROOT / 'data/raw' / src_id
    destination = dest_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    meta = tree[relative]
    expected_size = int(meta['size'])
    lfs = meta.get('lfs') or {}
    expected_sha = lfs.get('oid') if isinstance(lfs, dict) else None
    if expected_sha and expected_sha.startswith('sha256:'):
        expected_sha = expected_sha[7:]
    key = src_id + '/' + relative
    if destination.exists():
        actual_sha = sha_file(destination)
        if destination.stat().st_size != expected_size or (expected_sha and actual_sha != expected_sha):
            raise FileExistsError('Existing file does not match upstream metadata: ' + key)
        with LOCK:
            status['files'][key] = {'status': 'existing_verified', 'bytes': expected_size, 'sha256': actual_sha,
                                    'upstream_lfs_sha256': expected_sha, 'updated_utc': now()}
            put_json(RUN / 'status.json', status)
        return
    if shutil.disk_usage(ROOT).free < (expected_size + 10 * 1024**3):
        raise RuntimeError('Disk reserve would be breached: ' + key)
    url = cfg['download_endpoint'] + '/datasets/' + source['repo'] + '/resolve/' + source['revision'] + '/' + quote(relative, safe='/')
    last_error = None
    for attempt in (1, 2):
        partial = destination.with_name(destination.name + f'.partial.attempt{attempt}')
        if partial.exists():
            raise FileExistsError('Partial file already exists: ' + str(partial))
        try:
            digest, total, last_update = hashlib.sha256(), 0, time.monotonic()
            with LOCK:
                status['files'][key] = {'status': 'downloading', 'bytes': 0, 'expected_bytes': expected_size,
                                        'attempt': attempt, 'updated_utc': now()}
                put_json(RUN / 'status.json', status)
            with request(url, timeout=60) as response, partial.open('xb') as out:
                while True:
                    data = response.read(1024 * 1024)
                    if not data:
                        break
                    out.write(data)
                    digest.update(data)
                    total += len(data)
                    if total > expected_size:
                        raise ValueError('download exceeded upstream file size')
                    if time.monotonic() - last_update > 10:
                        with LOCK:
                            status['files'][key].update({'bytes': total, 'updated_utc': now()})
                            put_json(RUN / 'status.json', status)
                        last_update = time.monotonic()
            actual = digest.hexdigest()
            if total != expected_size or (expected_sha and actual != expected_sha):
                raise ValueError('download size or upstream LFS SHA256 mismatch')
            partial.rename(destination)
            with LOCK:
                status['files'][key] = {'status': 'complete', 'bytes': total, 'sha256': actual,
                                        'upstream_lfs_sha256': expected_sha, 'updated_utc': now()}
                put_json(RUN / 'status.json', status)
            print('DOWNLOADED', key, total, actual, flush=True)
            return
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            with LOCK:
                status['files'][key] = {'status': 'retrying' if attempt == 1 else 'failed',
                                        'error': last_error, 'attempt': attempt, 'updated_utc': now(),
                                        'partial_file_retained': str(partial.relative_to(ROOT)) if partial.exists() else None}
                put_json(RUN / 'status.json', status)
            print('DOWNLOAD_ERROR', key, last_error, flush=True)
    raise RuntimeError(key + ': ' + str(last_error))


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if RUN.exists():
        raise FileExistsError('Refusing to overwrite an existing download run')
    RUN.mkdir(parents=True)
    status = {'status': 'running', 'config_sha256': sha_file(CONFIG), 'files': {}, 'errors': {}, 'started_utc': now()}
    put_json(RUN / 'status.json', status)
    jobs, trees = [], {}
    for source in cfg['sources']:
        url = cfg['download_endpoint'] + '/api/datasets/' + source['repo'] + '/tree/' + source['revision'] + '?recursive=true&expand=true'
        try:
            with request(url) as response:
                tree = {item['path']: item for item in json.load(response) if item.get('type') == 'file'}
            missing = sorted(set(source['files']) - set(tree))
            if missing:
                raise ValueError('Files absent at pinned revision: ' + repr(missing))
            trees[source['id']] = tree
            jobs += [(source, path) for path in source['files']]
        except Exception as exc:
            status['errors'][source['id']] = f'{type(exc).__name__}: {exc}'
    put_json(RUN / 'status.json', status)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, source, path, trees[source['id']], cfg, status): (source['id'], path)
                   for source, path in jobs}
        for future in as_completed(futures):
            src_id, path = futures[future]
            try:
                future.result()
            except Exception as exc:
                with LOCK:
                    status['errors'][src_id + '/' + path] = f'{type(exc).__name__}: {exc}'
                    put_json(RUN / 'status.json', status)
    for source in cfg['sources']:
        src_id = source['id']
        expected = [src_id + '/' + path for path in source['files']]
        if all(status['files'].get(x, {}).get('status') in ('complete', 'existing_verified') for x in expected):
            card = {'source': source, 'download_endpoint': cfg['download_endpoint'],
                    'canonical_repo_url': cfg['canonical_endpoint'] + '/datasets/' + source['repo'],
                    'files': {x[len(src_id)+1:]: status['files'][x] for x in expected},
                    'status': 'downloaded_source_not_reviewed', 'downloaded_utc': now()}
            put_json(ROOT / 'data/raw' / src_id / 'SOURCE.json', card)
    status['status'] = 'complete' if not status['errors'] else 'complete_with_errors'
    status['finished_utc'] = now()
    put_json(RUN / 'status.json', status)
    print('DOWNLOAD_RUN_COMPLETE', status['status'], json.dumps(status['errors'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
