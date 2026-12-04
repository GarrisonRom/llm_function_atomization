#!/usr/bin/env python3
"""Materialize all 13 indexed candidate pools with existing quarantine applied.

Each output JSONL line wraps the untouched source record with provenance. Both
the retained and quarantined views are for review only. This is not a training
dataset, semantic approval, final-test freeze, or cross-source deduplication.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import shutil
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / 'outputs/data_audits'
INDEX = AUDITS / 'full_candidate_row_index_20261121_v0_2/manifest.json'
QUARANTINE = AUDITS / 'candidate_cross_split_quarantine_20261121_v0_1'
OVERLAY = AUDITS / 'candidate_review_overlay_20261121_v0_2/manifest.json'
OUT = ROOT / 'data/processed/all_candidate_review_staging_20261121_v0_1'
RESERVE = 35 * 1024**3


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
   h.update(part)
 return h.hexdigest()


def load(path):
 return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
 temp = path.with_name(path.name + '.tmp')
 temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
 os.replace(temp, path)


def gz_writer(path):
 raw = path.open('wb')
 gz = gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=4, mtime=0)
 return raw, io.TextIOWrapper(gz, encoding='utf8', newline='\n')


def main():
 if OUT.exists():
  raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE + 8 * 1024**3:
  raise RuntimeError('less than 43 GiB free before starting')
 OUT.mkdir(parents=True)
 state = {'status': 'verifying_sources', 'records_seen': 0}
 save(OUT / 'status.json', state)
 start = time.monotonic()
 try:
  index = load(INDEX)
  overlay = load(OVERLAY)
  if overlay['status'] != 'candidate_review_overlay_complete_not_semantically_approved':
   raise ValueError('review overlay is not complete')
  if overlay['index_manifest_sha256'] != sha(INDEX):
   raise ValueError('overlay and candidate index are inconsistent')
  qm = load(QUARANTINE / 'manifest.json')
  qpath = QUARANTINE / 'quarantine_records_by_group.jsonl.gz'
  if sha(qpath) != qm['files_sha256'][qpath.name]:
   raise ValueError('quarantine checksum mismatch')
  by_pool = defaultdict(dict)
  with gzip.open(qpath, 'rt', encoding='utf8') as f:
   for line in f:
    r = json.loads(line)
    old = by_pool[r['pool']].get(r['source_line'])
    if old is not None and old != r['sample_id']:
     raise ValueError('conflicting quarantine positions')
    by_pool[r['pool']][r['source_line']] = r['sample_id']
  if sum(len(x) for x in by_pool.values()) != qm['unique_pool_record_positions']:
   raise ValueError('quarantine position count mismatch')
  for source in index['sources']:
   if sha(ROOT / source['path']) != source['sha256']:
    raise ValueError('source digest mismatch: ' + source['path'])
  total = Counter()
  pool_reports = []
  for source in index['sources']:
   pool = source['pool']
   source_path = ROOT / source['path']
   target = OUT / (pool + '.review.jsonl.gz')
   excluded = OUT / (pool + '.quarantine.jsonl.gz')
   wanted = dict(by_pool.get(pool, {}))
   seen, kept, isolated = 0, 0, 0
   raw_out, output = gz_writer(target)
   raw_q, qout = gz_writer(excluded)
   try:
    opener = gzip.open if source_path.suffix == '.gz' else open
    with opener(source_path, 'rt', encoding='utf8') as f:
     for number, line in enumerate(f, 1):
      record = json.loads(line)
      sid = record.get('sample_id')
      if not isinstance(sid, str):
       raise ValueError('missing sample_id in ' + pool + ':' + str(number))
      wrapper = {'source_pool': pool, 'source_path': source['path'], 'source_sha256': source['sha256'],
                 'source_line': number, 'split_as_recorded': source['split'], 'sample_id': sid,
                 'record': record}
      serialized = json.dumps(wrapper, ensure_ascii=False, separators=(',', ':')) + '\n'
      if number in wanted:
       if sid != wanted.pop(number):
        raise ValueError('quarantine identity mismatch at ' + pool + ':' + str(number))
       qout.write(serialized)
       isolated += 1
      else:
       output.write(serialized)
       kept += 1
      seen += 1
      if seen % 50000 == 0:
       if shutil.disk_usage(ROOT).free < RESERVE:
        raise RuntimeError('35 GiB free-space reserve reached')
       state.update(status='materializing_review_only', pool=pool, pool_records=seen,
                    records_seen=total['seen']+seen, elapsed_seconds=round(time.monotonic()-start,1))
       save(OUT / 'status.json', state)
       print(json.dumps(state), flush=True)
   finally:
    output.close()
    qout.close()
    raw_out.close()
    raw_q.close()
   expected = index['per_pool'][pool]['rows']
   if seen != expected or wanted or kept + isolated != seen:
    raise ValueError('pool count or quarantine completeness mismatch: ' + pool)
   pool_reports.append({'pool': pool, 'split_as_recorded': source['split'],
    'source_path': source['path'], 'source_sha256': source['sha256'], 'seen': seen, 'review_view_rows': kept,
    'quarantine_rows': isolated, 'review_view_file': target.name, 'review_view_bytes': target.stat().st_size,
    'review_view_sha256': sha(target), 'quarantine_file': excluded.name,
    'quarantine_file_sha256': sha(excluded)})
   total.update({'seen': seen, 'review_view_rows': kept, 'quarantine_rows': isolated})
   print('POOL ' + json.dumps(pool_reports[-1], ensure_ascii=False), flush=True)
  if total['seen'] != index['rows'] or total['quarantine_rows'] != qm['unique_pool_record_positions']:
   raise ValueError('overall count mismatch')
  result = {'status': 'review_staging_materialized_not_training_or_final_test',
   'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-start,1),
   'counts': dict(total), 'pools': pool_reports, 'candidate_index_manifest_sha256': sha(INDEX),
   'review_overlay_manifest_sha256': sha(OVERLAY), 'quarantine_manifest_sha256': sha(QUARANTINE / 'manifest.json'),
   'script_sha256': sha(Path(__file__)),
   'limits': ['Review staging for the 13 explicitly indexed candidate pools only.',
    'Cross-split quarantine is applied solely to this view; sources and other builders are not modified.',
    'All retained records remain unreviewed or have only single-assistant observations, and are not approved for training.',
    'Multiple source versions, record formats and derived pools overlap; counts are not independent examples.',
    'No protected final-test content was read or frozen.',
    'No semantic near-duplicate, translation, reference correctness, rights or privacy approval follows from this view.',
    'Check the separately versioned Parquet review overlay by source_pool and source_line for known flags and observations.']}
  save(OUT / 'manifest.json', result)
  save(OUT / 'status.json', result)
  print('COMPLETE ' + json.dumps(dict(total)), flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted', error=str(exc), traceback=traceback.format_exc())
  save(OUT / 'status.json', state)
  raise


if __name__ == '__main__':
 main()
