#!/usr/bin/env python3
"""Partition unreviewed WikiEdits metadata by source Wikipedia page.

Only index, language, and URL columns are read: no original sentence, edited
sentence, gold correction, or test answer is used to choose page groups.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import gzip, hashlib, io, json, re, shutil, sys
sys.path.insert(0, '/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
import pyarrow.parquet as pq

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
SOURCE = ROOT / 'data/raw/wikiedits_multigec_quarantine_20261120_v0_1/wikiedits_multi_gec_metadata.parquet'
DEST = ROOT / 'outputs/data_audits/wikiedits_page_partition_20261120_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')
EXPECTED = '632ef0fc3663c69e70b4969212f8c615cbb6454fecef31f773c67e9ebeda46ee'
SEED = 'wikiedits-page-calibration-20261120-v1'
RESERVE = 35 * 1024**3

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def rank(language, page):
    return hashlib.sha256((SEED + '|' + language + '|' + page).encode('utf8')).hexdigest()

def page_key(url):
    if not isinstance(url, str): return None
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower()
        values = parse_qs(parsed.query).get('curid', [])
        if parsed.scheme not in ('http', 'https') or not re.fullmatch(r'[a-z0-9-]+\.wikipedia\.org', host): return None
        if len(values) != 1 or not values[0].isdigit() or int(values[0]) < 1: return None
        return host + '/' + str(int(values[0]))
    except ValueError:
        return None

def write(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='\n') as f:
                for row in rows: f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')

def main():
    if DEST.exists() or STAGE.exists(): raise FileExistsError('output exists')
    if shutil.disk_usage(ROOT).free < RESERVE + 1024**3: raise RuntimeError('disk reserve unavailable')
    if sha(SOURCE) != EXPECTED: raise ValueError('metadata source hash mismatch')
    rows = pq.read_table(SOURCE, columns=['index', 'language', 'url']).to_pylist()
    if len(rows) != len({str(r['index']) for r in rows}): raise ValueError('duplicate source index')
    grouped = defaultdict(set)
    unknown = []
    for row in rows:
        key = page_key(row['url'])
        language = str(row['language']) if row['language'] is not None else ''
        row['page_group'] = key
        if not key or not language:
            unknown.append(row)
        else:
            grouped[language].add(key)
    owner = {}
    for language, pages in grouped.items():
        for page in pages:
            if page in owner and owner[page] != language:
                raise ValueError('page maps to more than one language')
            owner[page] = language
    selected = set()
    unsplittable_languages = set()
    for language, pages in sorted(grouped.items()):
        ordered = sorted(pages, key=lambda p: (rank(language, p), p))
        if len(ordered) < 2:
            unsplittable_languages.add(language); continue
        n = max(1, (len(ordered) * 15) // 100)
        selected.update(ordered[:n])
    calibration, protected, quarantine = [], [], []
    for r in rows:
        key, lang = r['page_group'], str(r['language']) if r['language'] is not None else ''
        item = {'sample_id': 'wikiedits_multigec:e97c87e8caa4:' + str(r['index']),
            'source_index': r['index'], 'source_language_as_declared': lang,
            'source_revision_url': r['url'], 'page_group': key,
            'semantic_review_status': 'not_reviewed', 'rights_status': 'pending',
            'project_independence': 'not_established', 'accepted_test': False}
        if not key or not lang or lang in unsplittable_languages:
            item['reason'] = 'unparseable_page_or_unsplittable_language'; quarantine.append(item)
        elif key in selected:
            calibration.append(item)
        else:
            protected.append(item)
    cgroups = {r['page_group'] for r in calibration}
    pgroups = {r['page_group'] for r in protected}
    if cgroups & pgroups or len(calibration) + len(protected) + len(quarantine) != len(rows):
        raise ValueError('page partition alignment failure')
    STAGE.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, subset in [('calibration_index.jsonl.gz', calibration), ('protected_index.jsonl.gz', protected),
                         ('quarantine_index.jsonl.gz', quarantine)]:
        write(STAGE / name, sorted(subset, key=lambda r: r['sample_id']))
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'metadata_partition_only_not_frozen',
        'source': 'lang-uk/WikiEdits-MultiGEC', 'revision': 'e97c87e8caa49c12999cdf498252406a2115eae2',
        'source_metadata_sha256': EXPECTED, 'script_sha256': sha(Path(__file__)), 'seed': SEED,
        'selection': 'Per-language pages sorted by SHA256(seed|language|hostname/curid); first max(1,floor(.15*pages)) calibration when at least two page groups exist.',
        'input_columns': ['index', 'language', 'url'], 'rows': len(rows),
        'calibration_rows': len(calibration), 'protected_rows': len(protected), 'quarantined_rows': len(quarantine),
        'calibration_pages': len(cgroups), 'protected_pages': len(pgroups),
        'calibration_rows_by_language': dict(Counter(x['source_language_as_declared'] for x in calibration)),
        'protected_rows_by_language': dict(Counter(x['source_language_as_declared'] for x in protected)),
        'unsplittable_languages': sorted(unsplittable_languages), 'independent_human_reviews': 0,
        'warnings': ['Page groups are only separated within this source; cross-source history and near-duplicate checks remain undone.',
          'Texts and revisions have not been reviewed for task suitability, semantic correctness, language or rights.',
          'Wikipedia edits do not provide original editing instructions or prove the edit was correct.',
          'Protected is procedural separation, not proof that any record is an independent test or suitable for use.']}
    manifest['files'] = {p.name: sha(p) for p in STAGE.glob('*.gz')}
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True); f.write('\n')
    STAGE.rename(DEST)
    print('METADATA_PARTITION', json.dumps({k: manifest[k] for k in ('rows','calibration_rows','protected_rows','quarantined_rows','calibration_pages','protected_pages')}), flush=True)

if __name__ == '__main__': main()
