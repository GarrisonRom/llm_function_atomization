#!/usr/bin/env python3
"""Fetch pinned HelpSteer3 train sources with SHA checks; never train or relabel."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path.cwd()
CONFIG = ROOT / 'configs/data/helpsteer3_process_sources_v0_1.json'
RUN = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/helpsteer3_download_v0_1'

def now():
    return datetime.now(timezone.utc).isoformat()

def sha_file(path):
    d = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            d.update(block)
    return d.hexdigest()

def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(path)

def fetch(url, timeout=60):
    return urlopen(Request(url, headers={'User-Agent':'functional-process-research/0.1'}), timeout=timeout)

def main():
    config = json.loads(CONFIG.read_text(encoding='utf8'))
    RUN.mkdir(parents=True, exist_ok=False)
    state = {'status':'running', 'start_utc':now(), 'config_sha256':sha_file(CONFIG), 'files':{}, 'errors':{}}
    save(RUN / 'status.json', state)
    tree_url = f"{config['download_endpoint']}/api/datasets/{config['repo']}/tree/{config['revision']}?recursive=true&expand=true"
    with fetch(tree_url) as response:
        tree = {item['path']:item for item in json.load(response) if item.get('type') == 'file'}
    for rel in config['files']:
        try:
            meta = tree[rel]
            dest = ROOT / 'data/raw' / config['id'] / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = int(meta['size'])
            upstream_sha = (meta.get('lfs') or {}).get('oid')
            if upstream_sha and upstream_sha.startswith('sha256:'):
                upstream_sha = upstream_sha[7:]
            if dest.exists():
                digest = sha_file(dest)
                if dest.stat().st_size != size or (upstream_sha and digest != upstream_sha):
                    raise FileExistsError('Existing source differs from pinned metadata: ' + rel)
                state['files'][rel] = {'status':'existing_verified','bytes':size,'sha256':digest,'upstream_lfs_sha256':upstream_sha}
                save(RUN / 'status.json', state)
                continue
            if shutil.disk_usage(ROOT).free < size + 10 * 1024**3:
                raise RuntimeError('Disk reserve would be breached')
            url = f"{config['download_endpoint']}/datasets/{config['repo']}/resolve/{config['revision']}/{quote(rel, safe='/')}"
            error = None
            for attempt in (1,2,3):
                part = dest.with_name(dest.name + f'.partial.attempt{attempt}')
                if part.exists():
                    raise FileExistsError(str(part))
                try:
                    state['files'][rel] = {'status':'downloading','attempt':attempt,'expected_bytes':size,'updated_utc':now()}
                    save(RUN / 'status.json', state)
                    digest, total = hashlib.sha256(), 0
                    with fetch(url, timeout=90) as response, part.open('xb') as out:
                        for block in iter(lambda: response.read(1024 * 1024), b''):
                            out.write(block)
                            digest.update(block)
                            total += len(block)
                    actual = digest.hexdigest()
                    if total != size or (upstream_sha and actual != upstream_sha):
                        raise ValueError('Size or upstream LFS SHA mismatch')
                    part.rename(dest)
                    state['files'][rel] = {'status':'complete','bytes':total,'sha256':actual,'upstream_lfs_sha256':upstream_sha,'updated_utc':now()}
                    save(RUN / 'status.json', state)
                    print('DOWNLOADED', rel, total, actual, flush=True)
                    error = None
                    break
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    print('RETRY', rel, attempt, error, flush=True)
                    if attempt < 3:
                        time.sleep(attempt * 5)
            if error:
                raise RuntimeError(error)
        except Exception as exc:
            state['errors'][rel] = f'{type(exc).__name__}: {exc}'
            state['files'][rel] = {'status':'failed','error':state['errors'][rel],'updated_utc':now()}
            save(RUN / 'status.json', state)
            print('FAILED', rel, state['errors'][rel], flush=True)
    state['finish_utc'] = now()
    state['status'] = 'complete' if not state['errors'] else 'complete_with_errors'
    save(RUN / 'status.json', state)
    if not state['errors']:
        save(ROOT / 'data/raw' / config['id'] / 'SOURCE.json', {'source':config, 'files':state['files'], 'status':'downloaded_not_reviewed'})
    print('DOWNLOAD_FINISHED', state['status'], json.dumps(state['errors'], ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
