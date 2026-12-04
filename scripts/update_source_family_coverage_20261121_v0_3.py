#!/usr/bin/env python3
"""Extend a frozen coverage snapshot with HaluEval and SciFact staging."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/data_audits/source_family_coverage_20261121_v0_2'
STAGE = ROOT / 'data/processed/halueval_scifact_review_staging_20261121_v0_1/manifest.json'
OUT = ROOT / 'outputs/data_audits/source_family_coverage_20261121_v0_3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    previous = json.loads((OLD / 'manifest.json').read_text(encoding='utf8'))
    if sha(OLD / 'families.jsonl') != previous['families_sha256']:
        raise RuntimeError('previous family coverage hash mismatch')
    stage = json.loads(STAGE.read_text(encoding='utf8'))
    rows = [json.loads(x) for x in (OLD / 'families.jsonl').read_text(encoding='utf8').splitlines()]
    for family, source_prefix, label in (
        ('halueval_mirror', 'halueval_', 'unsplit_halueval_rows_staged_review_only'),
        ('scifact', 'scifact_train_', 'scifact_train_claims_linked_to_source_documents_review_only'),
    ):
        match = [x for x in rows if x['raw_family'] == family]
        if len(match) != 1:
            raise RuntimeError('missing or duplicated family: ' + family)
        staged = [x for x in stage['outputs'] if x['source'].startswith(source_prefix)]
        match[0].update({'review_scope_status': label, 'new_review_staged_files': len(staged),
                         'new_review_staged_file_records': sum(x['counts']['rows'] for x in staged)})
    OUT.mkdir(parents=True)
    target = OUT / 'families.jsonl'
    target.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows), encoding='utf8')
    result = {'status': 'family_coverage_join_not_semantic_or_rights_approval',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'families': len(rows),
              'by_status': dict(Counter(x['review_scope_status'] for x in rows)), 'families_sha256': sha(target),
              'prior_manifest_sha256': sha(OLD / 'manifest.json'), 'prior_families_sha256': sha(OLD / 'families.jsonl'),
              'halueval_scifact_staging_manifest_sha256': sha(STAGE), 'script_sha256': sha(Path(__file__)),
              'limits': ['Directory families and file records are different units; records can overlap between views.',
                         'HaluEval split and all source rights/semantics remain unresolved; SciFact corpus can be shared across splits.',
                         'Earlier direct opinions are not exhaustively counted; no training or final-test approval is given.']}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'families': len(rows), 'by_status': result['by_status']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
