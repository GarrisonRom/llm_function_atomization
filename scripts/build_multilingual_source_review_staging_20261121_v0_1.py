#!/usr/bin/env python3
"""Stage three pinned multilingual train files without assigning new labels."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import time
import traceback
import unicodedata

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/multilingual_source_review_staging_20261121_v0_1'
RESERVE = 35 * 1024**3
SPECS = (
 ('aya_dataset', 'data/train-00000-of-00001.parquet', 'aya_train'),
 ('oasst1', 'data/train-00000-of-00001-b42a775f407cee45.parquet', 'oasst1_train_messages'),
 ('ragtruth_de_translated', 'data/train-00000-of-00001.parquet', 'ragtruth_de_train'),
)


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
   h.update(b)
 return h.hexdigest()


def save(path, obj):
 temp = path.with_name(path.name + '.tmp')
 temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
 os.replace(temp, path)


def canonical_hash(value):
 if value is None:
  return None
 text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
 text = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
 return hashlib.sha256(text.encode('utf8')).hexdigest()


def json_safe(value, counter):
 if isinstance(value, float) and not math.isfinite(value):
  counter['nonfinite_numbers_encoded'] += 1
  return {'__nonfinite_float__': 'nan' if math.isnan(value) else ('infinity' if value > 0 else '-infinity')}
 if isinstance(value, dict):
  return {k: json_safe(v, counter) for k, v in value.items()}
 if isinstance(value, list):
  return [json_safe(v, counter) for v in value]
 return value


def leads(name, row):
 result = []
 if name == 'aya_train':
  for field in ('inputs', 'targets', 'language_code'):
   if not isinstance(row.get(field), str) or not row[field].strip():
    result.append('empty_or_nonstring_' + field)
 elif name == 'oasst1_train_messages':
  for field in ('message_id', 'text', 'role', 'message_tree_id'):
   if not isinstance(row.get(field), str) or not row[field].strip():
    result.append('empty_or_nonstring_' + field)
  if row.get('deleted') is True:
   result.append('source_deleted_flag_true')
 elif name == 'ragtruth_de_train':
  result.append('cross_language_source_group_unresolved')
  answer, labels = row.get('answer'), row.get('labels')
  if not isinstance(row.get('prompt'), str) or not isinstance(answer, str):
   result.append('missing_or_nonstring_prompt_or_answer')
  if not isinstance(labels, list):
   result.append('labels_not_list')
  else:
   for label in labels:
    if not isinstance(label, dict):
     result.append('label_not_object')
     continue
    start, end = label.get('start'), label.get('end')
    if (not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int)
        or isinstance(end, bool) or not isinstance(answer, str) or not (0 <= start <= end <= len(answer))):
     result.append('span_bounds_not_valid_for_answer')
 return sorted(set(result))


def main():
 if OUT.exists():
  raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE + 4 * 1024**3:
  raise RuntimeError('less than 39 GiB free before starting')
 OUT.mkdir(parents=True)
 state = {'status': 'verifying_sources', 'rows': 0}
 save(OUT / 'status.json', state)
 begin = time.monotonic()
 try:
  source_list = []
  for family, rel, name in SPECS:
   manifest_path = ROOT / 'data/raw' / family / 'SOURCE.json'
   source = json.loads(manifest_path.read_text(encoding='utf8'))
   if source.get('status') != 'complete':
    raise ValueError('source not complete: ' + family)
   item = next(x for x in source['files'] if x['path'] == rel)
   path = ROOT / 'data/raw' / family / rel
   if sha(path) != item['sha256']:
    raise ValueError('source checksum mismatch: ' + family)
   source_list.append({'name': name, 'family': family, 'repo': source['repo'], 'revision': source['revision'],
      'source_path': path.relative_to(ROOT).as_posix(), 'source_sha256': item['sha256'],
      'license_claim': source['license'], 'source_manifest_sha256': sha(manifest_path)})
  total, by_source, languages = Counter(), [], Counter()
  for source in source_list:
   name, path = source['name'], ROOT / source['source_path']
   pf = pq.ParquetFile(path)
   dst = OUT / (name + '.review.jsonl.gz')
   raw = dst.open('wb')
   compressed = gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=4, mtime=0)
   writer = io.TextIOWrapper(compressed, encoding='utf8', newline='\n')
   counts = Counter()
   try:
    for batch in pf.iter_batches(batch_size=256):
     for original in batch.to_pylist():
      n = counts['rows']
      if name == 'aya_train':
       language = original.get('language_code')
       group = {'normalized_input_representation_sha256': canonical_hash(original.get('inputs'))}
       task_hint = 'unassigned_requires_semantic_routing'
      elif name == 'oasst1_train_messages':
       language = original.get('lang')
       group = {'source_message_tree_id': original.get('message_tree_id'),
                'source_parent_id': original.get('parent_id')}
       task_hint = 'message_only_conversation_reconstruction_required'
      else:
       language = original.get('language')
       group = {'normalized_prompt_representation_sha256': canonical_hash(original.get('prompt'))}
       task_hint = 'judge_candidate_translation_alignment_not_verified'
      flags = leads(name, original)
      safe_record = json_safe(original, counts)
      wrapper = {'source_pool': name, 'source_id': source['repo'], 'source_revision': source['revision'],
       'source_path': source['source_path'], 'source_sha256': source['source_sha256'], 'source_split': 'train',
       'source_row_index_zero_based': n, 'language_as_recorded': language, 'operation_hint': task_hint,
       'source_license_claim': source['license_claim'], 'grouping_leads': group, 'structural_review_leads': flags,
       'semantic_status': 'not_reviewed', 'rights_status': 'not_cleared', 'privacy_status': 'not_reviewed',
       'training_ready': False, 'usable_as_final_test': False, 'source_record': safe_record}
      writer.write(json.dumps(wrapper, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
      counts['rows'] += 1
      if isinstance(language, str):
       languages[(name, language)] += 1
      for flag in flags:
       counts['lead/' + flag] += 1
      if counts['rows'] % 25000 == 0:
       if shutil.disk_usage(ROOT).free < RESERVE:
        raise RuntimeError('35 GiB free-space reserve reached')
       state.update(status='staging', source=name, source_rows=counts['rows'], rows=total['rows'] + counts['rows'])
       save(OUT / 'status.json', state)
       print(json.dumps(state), flush=True)
   finally:
    writer.close()
    raw.close()
   if counts['rows'] != pf.metadata.num_rows:
    raise ValueError('Parquet row count mismatch: ' + name)
   total.update(counts)
   by_source.append({**source, 'counts': dict(counts), 'file': dst.name, 'bytes': dst.stat().st_size,
                     'output_sha256': sha(dst)})
   print('SOURCE ' + json.dumps(by_source[-1]), flush=True)
  manifest = {'status': 'multilingual_source_review_staging_not_training_data',
   'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-begin,1),
   'counts': dict(total), 'sources': by_source,
   'language_as_recorded': [{'source': s, 'language': l, 'rows': n} for (s,l), n in sorted(languages.items())],
   'script_sha256': sha(Path(__file__)),
   'limits': ['Only the three named train files are read; no validation or test file is opened.',
    'Aya task operation is unassigned; OASST records are messages, not reconstructed conversations or finished SFT examples.',
    'RAGTruth German is translated from English RAGTruth; all links and cross-language group isolation remain unresolved.',
    'Source language fields, reference texts and annotations are not semantically validated.',
    'Source user identifiers and possible personal or copyrighted material are present; privacy and rights are not cleared.',
    'Non-finite numerical values, if any, use explicit tagged JSON objects instead of invalid JSON literals.',
    'Exact input hashes are only duplicate leads and do not prove independent splits.',
    'Records may overlap existing project views; counts are not unique task or training counts.']}
  save(OUT / 'manifest.json', manifest)
  save(OUT / 'status.json', manifest)
  print('COMPLETE ' + json.dumps(dict(total)), flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted', error=str(exc), traceback=traceback.format_exc())
  save(OUT / 'status.json', state)
  raise


if __name__ == '__main__':
 main()
