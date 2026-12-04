#!/usr/bin/env python3
"""Stage recovered multilingual WikiEdits rows strictly inside quarantine."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import shutil
import time
import traceback
import unicodedata

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/raw/wikiedits_multigec_quarantine_20261120_v0_3_recovered'
OUT = ROOT / 'data/processed/wikiedits_quarantine_review_20261121_v0_1'
RESERVE = 35 * 1024**3
NUM = re.compile(r'\d+(?:[.,]\d+)*', re.UNICODE)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    os.replace(temp, path)


def text_hash(value):
    if not isinstance(value, str):
        return None
    normalized = ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
    return hashlib.sha256(normalized.encode('utf8')).hexdigest() if normalized else None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 1024**3:
        raise RuntimeError('less than 36 GiB free before starting')
    sm = SRC / 'manifest.json'
    source = json.loads(sm.read_text(encoding='utf8'))
    path = SRC / source['file']
    if sha(path) != source['sha256']:
        raise RuntimeError('pinned source hash mismatch')
    OUT.mkdir(parents=True)
    save(OUT / 'status.json', {'status': 'scanning'})
    start, counts, languages = time.monotonic(), Counter(), Counter()
    try:
        dest = OUT / 'unsplit_quarantined_rows.review.jsonl.gz'
        pf = pq.ParquetFile(path)
        with gzip.open(dest, 'wt', encoding='utf8') as f:
            i = 0
            for batch in pf.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    text, correction = row.get('text'), row.get('correction')
                    flags = []
                    if not isinstance(text, str) or not text.strip():
                        flags.append('empty_or_nonstring_source')
                    if not isinstance(correction, str) or not correction.strip():
                        flags.append('empty_or_nonstring_correction')
                    if isinstance(text, str) and isinstance(correction, str):
                        if text == correction:
                            flags.append('source_and_correction_exactly_equal')
                        if '\ufffd' in text or '\ufffd' in correction:
                            flags.append('replacement_character')
                        a = Counter(NUM.findall(unicodedata.normalize('NFKC', text)))
                        b = Counter(NUM.findall(unicodedata.normalize('NFKC', correction)))
                        if a != b:
                            flags.append('numeric_tokens_differ')
                    language = row.get('language')
                    languages[str(language)] += 1
                    counts['rows'] += 1
                    for flag in flags:
                        counts['lead/' + flag] += 1
                    result = {'source_id': source['source'], 'source_revision': source['revision'],
                              'source_file': path.relative_to(ROOT).as_posix(), 'source_file_sha256': source['sha256'],
                              'source_row_index_zero_based': i, 'source_index_as_recorded': row.get('index'),
                              'source_split': 'unsplit_unknown_quarantined', 'language_as_recorded': language,
                              'operation_candidate': 'change_grammar_correction_only',
                              'source_text': text, 'source_correction': correction,
                              'normalized_source_text_sha256': text_hash(text),
                              'normalized_correction_sha256': text_hash(correction),
                              'structural_review_leads': flags, 'source_document_group': 'unresolved',
                              'semantic_status': 'not_reviewed', 'rights_status': 'not_cleared',
                              'privacy_status': 'not_cleared', 'training_ready': False,
                              'usable_as_final_test': False, 'source_quarantine_preserved': True}
                    f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                    i += 1
        result = {'status': 'quarantined_unsplit_review_material_not_training_or_test',
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-start, 1),
                  'source_manifest_sha256': sha(sm), 'source_file_sha256': source['sha256'],
                  'source_rows_from_parquet_footer': pf.metadata.num_rows, 'counts': dict(counts),
                  'languages_as_recorded': dict(sorted(languages.items())),
                  'review_file': dest.name, 'review_file_sha256': sha(dest), 'script_sha256': sha(Path(__file__)),
                  'limits': ['All rows stay quarantined; source split, document groups and attribution remain unresolved.',
                             'A grammatical correction candidate is narrower than general Change and is not automatically correct.',
                             'Numeric token differences and replacement characters are review leads, not errors; they may be intentional.',
                             'Exact normalized text hashes do not detect paraphrases or translation and do not establish independence.',
                             'No source records are edited, and no final-test or training approval is made.']}
        if counts['rows'] != pf.metadata.num_rows:
            raise RuntimeError('source row count mismatch')
        save(OUT / 'manifest.json', result)
        save(OUT / 'status.json', {'status': 'complete', 'counts': dict(counts)})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception:
        save(OUT / 'status.json', {'status': 'failed', 'counts': dict(counts), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
