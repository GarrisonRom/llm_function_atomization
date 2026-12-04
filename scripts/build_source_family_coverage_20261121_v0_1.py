#!/usr/bin/env python3
"""Join existing source links to the new review index; do not approve data."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
LINKS = ROOT / 'outputs/data_audits/raw_source_links_20261121_v0_1/families.jsonl'
ROW_INDEX = ROOT / 'outputs/data_audits/raw_record_review_index_20261121_v0_1/manifest.json'
GROUND = ROOT / 'data/processed/grounded_judge_review_staging_20261121_v0_2/manifest.json'
DIRECT = ROOT / 'outputs/data_audits/grounded_process_direct_review_20261121_v0_1/reviews.jsonl'
OUT = ROOT / 'outputs/data_audits/source_family_coverage_20261121_v0_1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family_from_path(path):
    parts = Path(path).parts
    return parts[2] if len(parts) >= 3 and parts[:2] == ('data', 'raw') else None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    families = [json.loads(line) for line in LINKS.read_text(encoding='utf8').splitlines()]
    index = json.loads(ROW_INDEX.read_text(encoding='utf8'))
    ground = json.loads(GROUND.read_text(encoding='utf8'))
    direct = [json.loads(line) for line in DIRECT.read_text(encoding='utf8').splitlines()]
    by_family = defaultdict(list)
    for row in index['files']:
        by_family[row['family']].append(row)
    ground_by_family = defaultdict(list)
    for row in ground['sources']:
        family = family_from_path(row['path'])
        if family:
            ground_by_family[family].append(row)
    direct_by_family = Counter(family_from_path(row['original_source_path']) for row in direct)
    output, summary = [], Counter()
    for family in families:
        name = family['raw_family']
        indexed, staged = by_family[name], ground_by_family[name]
        if indexed:
            status = 'source_rows_indexed_for_review'
        elif staged:
            status = 'named_grounded_source_rows_staged_for_review'
        elif 'quarantine' in name:
            status = 'quarantine_or_recovery_not_in_new_raw_index'
        elif name == 'feedback_collection':
            status = 'no_dataset_records_in_source_folder_snapshot'
        elif name == 'cnn_dailymail_1_0':
            status = 'source_manifest_incomplete_separate_subset_indexed'
        else:
            status = 'not_in_new_raw_row_index'
        summary[status] += 1
        claims = sorted({str(c['declared_license']) for c in family.get('config_claims', []) if c.get('declared_license')})
        output.append({'raw_family': name, 'linked_sources': family.get('linked_sources', []),
                       'link_kind': family.get('link_kind'), 'license_claims_from_existing_configs': claims,
                       'review_scope_status': status,
                       'row_indexed_files': len(indexed),
                       'row_indexed_file_records': sum(x.get('counts', {}).get('rows', 0) for x in indexed),
                       'row_index_scopes': sorted({x['scope'] for x in indexed}),
                       'grounded_review_staged_files': len(staged),
                       'grounded_review_staged_file_records': sum(x['counts']['rows'] for x in staged),
                       'direct_opinions_in_named_batch': direct_by_family[name],
                       'semantic_review_status': 'not_complete', 'rights_status': 'not_cleared',
                       'privacy_status': 'not_cleared', 'training_ready': False, 'final_test_ready': False})
    OUT.mkdir(parents=True)
    rows = OUT / 'families.jsonl'
    rows.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in output), encoding='utf8')
    manifest = {'status': 'family_coverage_join_not_semantic_or_rights_approval',
                'created_utc': datetime.now(timezone.utc).isoformat(), 'families': len(output),
                'by_status': dict(summary), 'families_sha256': sha(rows),
                'source_files': {p.relative_to(ROOT).as_posix(): sha(p) for p in (LINKS, ROW_INDEX, GROUND, DIRECT)},
                'script_sha256': sha(Path(__file__)),
                'limits': ['Directory families, source files, file records and direct opinions are different units.',
                           'The same source can appear in several families or files; staged counts overlap indexed counts.',
                           'Named direct opinions only count this batch and are not a total for earlier audit files.',
                           'Source-card and config license statements are claims, not clearance of component rights or privacy.',
                           'No protected source is approved as a final test, and no records are marked training ready.']}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'families': len(output), 'by_status': dict(summary)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
