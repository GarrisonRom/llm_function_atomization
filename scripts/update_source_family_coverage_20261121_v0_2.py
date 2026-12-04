#!/usr/bin/env python3
"""Extend the frozen family coverage snapshot with WikiEdits quarantine staging."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/data_audits/source_family_coverage_20261121_v0_1'
WIKI = ROOT / 'data/processed/wikiedits_quarantine_review_20261121_v0_1/manifest.json'
OUT = ROOT / 'outputs/data_audits/source_family_coverage_20261121_v0_2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    old_manifest = json.loads((OLD / 'manifest.json').read_text(encoding='utf8'))
    if sha(OLD / 'families.jsonl') != old_manifest['families_sha256']:
        raise RuntimeError('prior family coverage hash mismatch')
    wiki = json.loads(WIKI.read_text(encoding='utf8'))
    rows = [json.loads(x) for x in (OLD / 'families.jsonl').read_text(encoding='utf8').splitlines()]
    chosen = [x for x in rows if x['raw_family'] == 'wikiedits_multigec_quarantine_20261120_v0_3_recovered']
    if len(chosen) != 1:
        raise RuntimeError('recovered WikiEdits family missing or duplicated')
    chosen[0].update({'review_scope_status': 'quarantined_unsplit_wikiedits_rows_staged_for_review',
                      'quarantined_review_staged_files': 1,
                      'quarantined_review_staged_file_records': wiki['counts']['rows'],
                      'quarantine_preserved': True})
    OUT.mkdir(parents=True)
    target = OUT / 'families.jsonl'
    target.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows), encoding='utf8')
    result = {'status': 'family_coverage_join_not_semantic_or_rights_approval',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'families': len(rows),
              'by_status': dict(Counter(x['review_scope_status'] for x in rows)),
              'families_sha256': sha(target), 'prior_manifest_sha256': sha(OLD / 'manifest.json'),
              'prior_families_sha256': sha(OLD / 'families.jsonl'), 'wikiedits_manifest_sha256': sha(WIKI),
              'script_sha256': sha(Path(__file__)),
              'limits': ['Directory families and file records are different units; records can overlap between views.',
                         'WikiEdits remains quarantined; source grouping, rights, privacy and semantic review are pending.',
                         'Earlier direct opinions are not exhaustively counted; no training or final-test approval is given.']}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'families': len(rows), 'by_status': result['by_status']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
