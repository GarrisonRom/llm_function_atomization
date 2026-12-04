#!/usr/bin/env python3
"""Find exact normalized source-text leads against the indexed raw sources."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import sqlite3
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / 'data/processed/wikiedits_quarantine_review_20261121_v0_1'
GROUPS = ROOT / 'outputs/data_audits/raw_fingerprint_groups_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/wikiedits_raw_duplicate_leads_20261121_v0_1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    wm = json.loads((WIKI / 'manifest.json').read_text(encoding='utf8'))
    gm = json.loads((GROUPS / 'manifest.json').read_text(encoding='utf8'))
    path, db_path = WIKI / wm['review_file'], GROUPS / gm['database_file']
    if sha(path) != wm['review_file_sha256'] or sha(db_path) != gm['database_sha256']:
        raise RuntimeError('input checksum mismatch')
    OUT.mkdir(parents=True)
    db = sqlite3.connect('file:' + str(db_path) + '?mode=ro', uri=True)
    dest = OUT / 'matches.jsonl.gz'
    rows, matched_rows, n_matches, family_hits = 0, 0, 0, Counter()
    with gzip.open(path, 'rt', encoding='utf8') as src, gzip.open(dest, 'wt', encoding='utf8') as target:
        for line in src:
            row = json.loads(line)
            rows += 1
            text = row.get('source_text')
            if not isinstance(text, str):
                continue
            normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
            if not normalized:
                continue
            payload = json.dumps([normalized], ensure_ascii=False, separators=(',', ':')).encode('utf8')
            digest = hashlib.sha256(payload).digest()
            matches = db.execute('''SELECT f.family, f.source_path, f.scope, h.row_index
                FROM fingerprints h JOIN files f ON f.file_id=h.file_id
                WHERE h.kind=1 AND h.digest=?''', (digest,)).fetchall()
            if matches:
                matched_rows += 1
            for family, source_path, scope, row_index in matches:
                result = {'wikiedits_source_row_index_zero_based': row['source_row_index_zero_based'],
                          'wikiedits_language_as_recorded': row['language_as_recorded'],
                          'matched_family': family, 'matched_source_path': source_path,
                          'matched_scope': scope, 'matched_source_row_index_zero_based': row_index,
                          'normalized_single_field_sha256': digest.hex(),
                          'finding': 'duplicate_lead_not_confirmed_full_task', 'quarantine_preserved': True}
                target.write(json.dumps(result, ensure_ascii=False) + '\n')
                family_hits[family] += 1
                n_matches += 1
    db.close()
    result = {'status': 'quarantined_source_duplicate_leads_not_exclusion_or_split_clearance',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'wikiedits_rows_seen': rows,
              'wikiedits_rows_with_at_least_one_match': matched_rows, 'match_pairs': n_matches,
              'matched_family_pair_rows': dict(family_hits), 'matches_file': dest.name, 'matches_sha256': sha(dest),
              'wikiedits_manifest_sha256': sha(WIKI / 'manifest.json'), 'raw_groups_manifest_sha256': sha(GROUPS / 'manifest.json'),
              'database_sha256': gm['database_sha256'], 'script_sha256': sha(Path(__file__)),
              'limits': ['Only normalized source text is compared against one-field input leads; output and full context may differ.',
                         'One WikiEdits row may match several file rows; pair counts are not independent examples.',
                         'The quarantined source remains unsplit and unapproved; no records are removed or released.',
                         'No semantic near-duplicate, paraphrase, translation or held-out source comparison is performed.']}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
