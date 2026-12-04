#!/usr/bin/env python3
"""Prepare source-grounded review material without approving labels or splits."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import time
import traceback

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/halueval_scifact_review_staging_20261121_v0_1'
RESERVE = 35 * 1024**3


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


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * 1024**3:
        raise RuntimeError('less than 37 GiB free before starting')
    hdir, sdir = ROOT / 'data/raw/halueval_mirror', ROOT / 'data/raw/scifact'
    hm, sm = (json.loads((d / 'SOURCE.json').read_text(encoding='utf8')) for d in (hdir, sdir))
    hspec = [x for x in hm['files'] if x['path'].endswith('.parquet')]
    archive = sdir / 'data.tar.gz'
    if len(hspec) != 3 or sha(archive) != sm['files'][0]['sha256']:
        raise RuntimeError('source manifest or SciFact archive mismatch')
    for item in hspec:
        if sha(hdir / item['path']) != item['sha256']:
            raise RuntimeError('HaluEval source checksum mismatch: ' + item['path'])
    OUT.mkdir(parents=True)
    save(OUT / 'status.json', {'status': 'staging'})
    start, counts, outputs = time.monotonic(), Counter(), []
    try:
        for item in sorted(hspec, key=lambda x: x['path']):
            path = hdir / item['path']
            task = path.relative_to(hdir).parts[0]
            dest = OUT / ('halueval_' + task + '.review.jsonl.gz')
            c = Counter()
            with gzip.open(dest, 'wt', encoding='utf8') as f:
                i = 0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                    for row in batch.to_pylist():
                        texts = [v for v in row.values() if isinstance(v, str)]
                        flags = []
                        if len(texts) != len(row) or any(not x.strip() for x in texts):
                            flags.append('empty_or_nonstring_source_field')
                        if any('\ufffd' in x for x in texts):
                            flags.append('replacement_character')
                        c['rows'] += 1
                        for flag in flags:
                            c['lead/' + flag] += 1
                        record = {'source_id': hm['repo'], 'source_revision': hm['revision'],
                                  'source_file': path.relative_to(ROOT).as_posix(), 'source_file_sha256': item['sha256'],
                                  'source_row_index_zero_based': i, 'source_split': 'unsplit_unknown',
                                  'source_task': task, 'operation_candidate': 'judge_response_against_material',
                                  'source_record': row, 'source_labels_status': 'model_generated_not_verified',
                                  'structural_review_leads': flags, 'semantic_status': 'not_reviewed',
                                  'rights_status': 'not_cleared', 'privacy_status': 'not_cleared',
                                  'training_ready': False, 'usable_as_final_test': False}
                        f.write(json.dumps(record, ensure_ascii=False) + '\n')
                        i += 1
            counts.update(c)
            outputs.append({'source': 'halueval_' + task, 'file': dest.name, 'counts': dict(c), 'sha256': sha(dest)})
        with tarfile.open(archive, 'r:gz') as tar:
            # These exact members only: no dev, test or cross-validation claims are read.
            train = tar.extractfile('data/claims_train.jsonl')
            if train is None:
                raise RuntimeError('training claims member missing')
            claims = [json.loads(line) for line in train]
            needed = set()
            for claim in claims:
                needed.update(str(x) for x in claim.get('cited_doc_ids', []))
                needed.update(str(x) for x in claim.get('evidence', {}).keys())
            corpus = tar.extractfile('data/corpus.jsonl')
            if corpus is None:
                raise RuntimeError('source corpus member missing')
            docs = {}
            for line in corpus:
                doc = json.loads(line)
                docid = str(doc.get('doc_id'))
                if docid in needed:
                    if docid in docs:
                        raise RuntimeError('duplicate corpus document ID: ' + docid)
                    docs[docid] = doc
        dest = OUT / 'scifact_train_claims.review.jsonl.gz'
        c = Counter()
        with gzip.open(dest, 'wt', encoding='utf8') as f:
            for i, claim in enumerate(claims):
                cited = [str(x) for x in claim.get('cited_doc_ids', [])]
                evidence = claim.get('evidence', {})
                ids = sorted(set(cited) | {str(x) for x in evidence.keys()})
                missing = [x for x in ids if x not in docs]
                bad_indices = []
                for docid, evidence_sets in evidence.items():
                    doc = docs.get(str(docid))
                    for es in evidence_sets:
                        for sent in es.get('sentences', []):
                            if doc is None or not isinstance(sent, int) or isinstance(sent, bool) or not 0 <= sent < len(doc.get('abstract', [])):
                                bad_indices.append({'doc_id': docid, 'sentence_index': sent})
                flags = []
                if missing:
                    flags.append('cited_or_evidence_document_missing')
                if bad_indices:
                    flags.append('evidence_sentence_index_out_of_range')
                if not evidence:
                    flags.append('no_annotated_evidence_sets')
                c['rows'] += 1
                for flag in flags:
                    c['lead/' + flag] += 1
                record = {'source_id': 'allenai/scifact', 'source_archive_sha256': sm['files'][0]['sha256'],
                          'source_archive_member': 'data/claims_train.jsonl', 'source_row_index_zero_based': i,
                          'source_split': 'train', 'operation_candidate': 'judge_claim_against_abstract',
                          'source_claim': claim, 'linked_cited_or_evidence_documents': [docs[x] for x in ids if x in docs],
                          'missing_document_ids': missing, 'invalid_evidence_indices': bad_indices,
                          'structural_review_leads': flags, 'semantic_status': 'not_reviewed',
                          'license_claim': sm.get('license'), 'rights_status': 'not_cleared',
                          'privacy_status': 'not_cleared', 'training_ready': False, 'usable_as_final_test': False}
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        counts.update(c)
        outputs.append({'source': 'scifact_train_claims', 'file': dest.name, 'counts': dict(c),
                        'linked_unique_document_ids': len(docs), 'required_unique_document_ids': len(needed),
                        'sha256': sha(dest)})
        result = {'status': 'source_review_staging_not_training_or_final_test',
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-start, 1),
                  'source_manifests': {'halueval': sha(hdir / 'SOURCE.json'), 'scifact': sha(sdir / 'SOURCE.json')},
                  'counts': dict(counts), 'outputs': outputs, 'script_sha256': sha(Path(__file__)),
                  'limits': ['HaluEval has an unsplit/unknown split here and remains review-only; source labels are not verified.',
                             'SciFact claim train member and shared corpus only were read; no dev/test or cross-validation claims were opened.',
                             'SciFact corpus may be shared with other splits; linked documents are not evidence of split independence.',
                             'Missing evidence annotations are leads, not necessarily errors or unsupported claims.',
                             'Source article rights, noncommercial terms, privacy, semantic correctness and cross-source leakage remain unresolved.',
                             'No source records are edited and no training or final-test eligibility is assigned.']}
        save(OUT / 'manifest.json', result)
        save(OUT / 'status.json', {'status': 'complete', 'counts': dict(counts)})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception:
        save(OUT / 'status.json', {'status': 'failed', 'counts': dict(counts), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
