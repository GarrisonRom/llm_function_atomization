#!/usr/bin/env python3
"""Join the saved raw-file snapshot, structure catalog and source-card claims.

This is a navigation and provenance aid. It does not approve any records,
infer legal permissions, read test items, or estimate the number of distinct
examples. Source identifiers are joined only by exact family/config ID.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / 'outputs/data_audits/project_dataset_coverage_register_20261121_v0_1'
CATALOG = ROOT / 'outputs/data_audits/raw_source_metadata_catalog_20261121_v0_2'
OUTPUT = ROOT / 'outputs/data_audits/raw_source_processing_register_20261121_v0_1'
CONFIG_NAMES = (
    'configs/data/sources.json',
    'configs/data/direct_sources.json',
    'configs/data/additional_sources_v0_7.json',
    'configs/data/weak_function_sources_v0_8.json',
    'configs/data/function_process_external_sources_v0_1.json',
    'configs/data/helpsteer3_process_sources_v0_1.json',
    'configs/data/prosocial_dialog_sources_v0_1.json',
)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def jsonlines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def source_entries():
    result = defaultdict(list)
    for rel in CONFIG_NAMES:
        path = ROOT / rel
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding='utf8'))
        if isinstance(obj, dict) and isinstance(obj.get('datasets'), list):
            rows = obj['datasets']
        elif isinstance(obj, dict) and isinstance(obj.get('sources'), list):
            rows = obj['sources']
        else:
            rows = [obj]
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('id'), str):
                continue
            result[row['id']].append({
                'config_path': rel, 'config_sha256': digest(path),
                'declared_id': row['id'], 'repo': row.get('repo'),
                'revision': row.get('revision'),
                'declared_license': row.get('license', row.get('declared_license')),
                'card_url': row.get('card_url', row.get('source_url')),
                'use': row.get('use', row.get('operation_candidates')),
                'notes': row.get('note', row.get('notes')),
            })
    return result


def frontmatter_license(path):
    # Capture front-matter metadata only. The surrounding card and constituent
    # licenses still have to be read and reconciled separately.
    try:
        raw = path.read_bytes()
        text = raw.decode('utf8')
    except (OSError, UnicodeError) as exc:
        return {'path': path.relative_to(ROOT).as_posix(), 'error': type(exc).__name__}
    lines = text.splitlines()
    values = []
    if lines and lines[0].strip() == '---':
        for line in lines[1:]:
            if line.strip() == '---':
                break
            if re.match(r'^\s*(license|license_name|license_link):', line, re.I):
                values.append(line.strip())
    return {'path': path.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(raw).hexdigest(),
            'frontmatter_license_lines': values,
            'full_card_and_constituent_rights_reviewed': False}


def data_format(path):
    low = path.lower()
    if '/.cache/' in low:
        return 'download_cache_metadata_or_lock'
    if low.endswith(('.partial', '.part', '.incomplete')):
        return 'incomplete_or_quarantined_fragment'
    if low.endswith('.parquet'):
        return 'parquet'
    if low.endswith('.jsonl.gz'):
        return 'jsonl.gz'
    if low.endswith('.jsonl'):
        return 'jsonl'
    if low.endswith('.tsv'):
        return 'tsv'
    if low.endswith('.csv'):
        return 'csv'
    if low.endswith(('.tar.gz', '.zip')):
        return 'archive'
    if low.endswith('.json'):
        return 'json_not_yet_classified'
    return 'card_code_or_other'


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    coverage_manifest = json.loads((COVERAGE / 'manifest.json').read_text(encoding='utf8'))
    if digest(COVERAGE / 'files.jsonl') != coverage_manifest['files_index_sha256']:
        raise ValueError('coverage index checksum mismatch')
    catalog_manifest = json.loads((CATALOG / 'manifest.json').read_text(encoding='utf8'))
    if digest(CATALOG / 'files.jsonl') != catalog_manifest['files_sha256']:
        raise ValueError('raw metadata catalog checksum mismatch')
    source = source_entries()
    catalog = {row['path']: row for row in jsonlines(CATALOG / 'files.jsonl')}
    families = defaultdict(list)
    for row in jsonlines(COVERAGE / 'files.jsonl'):
        bits = row['path'].split('/')
        if len(bits) >= 4 and bits[:2] == ['data', 'raw']:
            families[bits[2]].append(row)
    rows = []
    for family, files in sorted(families.items()):
        formats = Counter(data_format(x['path']) for x in files)
        scans = Counter()
        for f in files:
            record = catalog.get(f['path'])
            if record is not None:
                scans[record['status']] += 1
        cards = []
        for f in files:
            name = Path(f['path']).name.lower()
            if '/.cache/' not in f['path'].lower() and name in {'readme.md', 'license', 'license.txt', 'readme.txt'}:
                p = ROOT / f['path']
                if p.is_file() and not p.is_symlink():
                    cards.append(frontmatter_license(p))
        claims = source.get(family, [])
        rows.append({
            'raw_family': family,
            'snapshot_files': len(files),
            'snapshot_bytes': sum(x['bytes'] for x in files),
            'formats_including_cache_and_metadata': dict(sorted(formats.items())),
            'structure_catalog_status_counts': dict(sorted(scans.items())),
            'exact_id_config_claims': claims,
            'config_join_status': 'exact_id_match' if claims else 'no_exact_id_match_manual_link_needed',
            'source_cards': cards,
            'quarantine_name_present': 'quarantine' in family.lower(),
            'permissions_and_component_rights': 'unresolved',
            'functional_task_appropriateness': 'not_determined_by_register',
            'reference_semantics': 'not_determined_by_register',
            'ready_for_training_or_distribution': False,
        })
    OUTPUT.mkdir(parents=True, exist_ok=False)
    out = OUTPUT / 'families.jsonl'
    out.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows), encoding='utf8')
    manifest = {
        'status': 'raw_family_register_complete_semantic_and_rights_review_pending',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'families': len(rows),
        'families_with_exact_config_id': sum(bool(x['exact_id_config_claims']) for x in rows),
        'families_without_exact_config_id': sum(not x['exact_id_config_claims'] for x in rows),
        'families_with_card_file': sum(bool(x['source_cards']) for x in rows),
        'snapshot_raw_files_in_families': sum(x['snapshot_files'] for x in rows),
        'coverage_manifest_sha256': digest(COVERAGE / 'manifest.json'),
        'metadata_manifest_sha256': digest(CATALOG / 'manifest.json'),
        'config_sha256': {p: digest(ROOT / p) for p in CONFIG_NAMES if (ROOT / p).exists()},
        'families_sha256': digest(out), 'script_sha256': digest(Path(__file__)),
        'limits': [
            'A folder family is not necessarily a unique dataset; subsets, versions and caches can overlap.',
            'The underlying file inventory is a snapshot and excludes later changes.',
            'Source config matching is exact ID only; no match does not mean no license exists.',
            'Config declarations and card front matter are recorded claims, not legal clearance.',
            'A dataset-level license may not cover every source article, repository, translation or generated content.',
            'No record-level semantic, privacy or independent-test conclusion follows from this register.',
        ],
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: manifest[k] for k in ('status', 'families', 'families_with_exact_config_id',
          'families_without_exact_config_id', 'families_with_card_file')}))


if __name__ == '__main__':
    main()
