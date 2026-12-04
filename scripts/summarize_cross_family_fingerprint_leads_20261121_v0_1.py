#!/usr/bin/env python3
"""Summarize cross-family normalized-input hash leads from the review database."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, groupby
from pathlib import Path
import hashlib
import json
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'outputs/data_audits/raw_fingerprint_groups_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/cross_family_fingerprint_leads_20261121_v0_1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest_path = INPUT / 'manifest.json'
    source = json.loads(manifest_path.read_text(encoding='utf8'))
    db_path = INPUT / source['database_file']
    if sha(db_path) != source['database_sha256']:
        raise RuntimeError('fingerprint database checksum mismatch')
    db = sqlite3.connect('file:' + str(db_path) + '?mode=ro', uri=True)
    cursor = db.execute('''SELECT g.digest, f.family
        FROM duplicate_groups AS g
        JOIN fingerprints AS h ON h.kind = g.kind AND h.digest = g.digest
        JOIN files AS f ON f.file_id = h.file_id
        WHERE g.kind = 1 AND g.family_count > 1
        GROUP BY g.digest, f.family ORDER BY g.digest, f.family''')
    pairs, appearances, examples = Counter(), Counter(), defaultdict(list)
    group_count = 0
    for digest, entries in groupby(cursor, key=lambda x: x[0]):
        families = sorted({row[1] for row in entries})
        if len(families) < 2:
            raise RuntimeError('cross-family group has fewer than two families')
        group_count += 1
        appearances.update(families)
        for pair in combinations(families, 2):
            pairs[pair] += 1
            if len(examples[pair]) < 2:
                examples[pair].append(digest.hex())
    db.close()
    expected = next(x['groups_with_multiple_families'] for x in source['groups'] if x['kind'] == 'normalized_input_lead')
    if group_count != expected:
        raise RuntimeError('cross-family group accounting mismatch')
    OUT.mkdir(parents=True)
    pair_rows = [{'family_a': a, 'family_b': b, 'shared_normalized_hash_groups': n,
                  'example_digests': examples[(a, b)]} for (a, b), n in pairs.most_common()]
    p = OUT / 'family_pairs.json'
    p.write_text(json.dumps(pair_rows, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    result = {'status': 'cross_family_exact_normalized_input_leads_not_confirmed_duplicates',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'source_manifest_sha256': sha(manifest_path),
              'source_database_sha256': source['database_sha256'], 'cross_family_groups': group_count,
              'family_appearances_in_groups': dict(appearances), 'family_pairs': len(pair_rows),
              'pairs_sha256': sha(p), 'script_sha256': sha(Path(__file__)),
              'limits': ['Each group can contribute to several family pairs, so pair counts cannot be summed as unique groups.',
                         'Source-specific selected input fields may omit choices, material, dialogue context or output.',
                         'Hashes use NFKC, case folding and whitespace normalization; matches are leads, not identical full tasks or confirmed errors.',
                         'Only train-side and named unsplit source files are included; no train-versus-test isolation is established.',
                         'No paraphrase, translation or semantic-near-duplicate identification is performed.']}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'groups': group_count, 'top_pairs': pair_rows[:8]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
