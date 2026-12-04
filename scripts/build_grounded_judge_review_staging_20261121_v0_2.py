#!/usr/bin/env python3
"""Stage train-side RAGTruth/RAGBench answer-checking material for review.

The original source record is preserved in each wrapper; source annotations
remain unverified annotations, never transformed into approved reference labels.
Only explicitly pinned train files are read. No protected split is opened.
"""
from collections import Counter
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
import unicodedata

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/grounded_judge_review_staging_20261121_v0_2'
RAGTRUTH = ROOT / 'data/raw/ragtruth_processed/SOURCE.json'
RAGBENCH = ROOT / 'data/raw/process_source_recovered_20261120_v0_1/manifest.json'
RESERVE = 35 * 1024**3
# Observed non-sentence marker strings in the two named train sources. They
# are kept as source text; recognizing them does not validate their meaning.
NON_DOCUMENT_MARKERS = {'general', 'supported_without_sentence', 'well_known_fact', 'numerical_reasoning'}


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
   h.update(part)
 return h.hexdigest()


def save(path, obj):
 tmp = path.with_name(path.name + '.tmp')
 tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
 os.replace(tmp, path)


def norm_hash(value):
 if value is None:
  return None
 text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
 text = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
 return hashlib.sha256(text.encode('utf8')).hexdigest()


def sources():
 rt = json.loads(RAGTRUTH.read_text(encoding='utf8'))
 rel = 'data/train-00000-of-00001.parquet'
 item = rt['files'][rel]
 if item['status'] != 'complete':
  raise ValueError('RAGTruth training file is not complete')
 out = [{'name': 'ragtruth_processed_train', 'path': 'data/raw/ragtruth_processed/' + rel,
  'sha256': item['sha256'], 'source_id': rt['source']['repo'],
  'revision': rt['source']['revision'], 'license_claim': rt['source']['declared_license'],
  'origin_annotation': 'source_hallucination_spans_and_processed_flags_not_independently_verified'}]
 rb = json.loads(RAGBENCH.read_text(encoding='utf8'))
 for folder in ('emanual', 'cuad'):
  source = next(x for x in rb['sources'] if x['id'] == 'rungalileo/ragbench' and x['folder'] == folder)
  item = next(x for x in source['files'] if x['file'].endswith('/train-00000-of-00001.parquet'))
  if item['status'] != 'lfs_verified_review_pending':
   raise ValueError('RAGBench train file is not verified')
  out.append({'name': 'ragbench_' + folder + '_train',
   'path': 'data/raw/process_source_recovered_20261120_v0_1/ragbench/' + item['file'],
   'sha256': item['sha256'], 'source_id': source['id'], 'revision': source['revision'],
   'license_claim': source['declared_license'],
   'origin_annotation': 'source_model_generated_feedback_not_independent_gold'})
 return out


def ragtruth_leads(row):
 leads = []
 if not isinstance(row.get('query'), str) or not isinstance(row.get('context'), str) or not isinstance(row.get('output'), str):
  leads.append('missing_or_nonstring_query_context_or_response')
 try:
  labels = json.loads(row.get('hallucination_labels'))
 except (TypeError, ValueError):
  return leads + ['hallucination_labels_not_parseable_json']
 if not isinstance(labels, list):
  return leads + ['hallucination_labels_not_list']
 response = row.get('output')
 for label in labels:
  if not isinstance(label, dict):
   leads.append('span_annotation_not_object')
   continue
  start, end, text = label.get('start'), label.get('end'), label.get('text')
  if not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int) or isinstance(end, bool) or not isinstance(response, str) or not (0 <= start <= end <= len(response)):
   leads.append('span_bounds_not_valid_for_response')
  elif not isinstance(text, str) or response[start:end] != text:
   leads.append('span_text_not_exact_at_declared_offsets')
 return sorted(set(leads))


def pair_keys(value, nested=False):
 if not isinstance(value, list):
  return None, False
 rows = []
 for item in value:
  if nested:
   if not isinstance(item, list):
    return None, False
   rows.extend(item)
  else:
   rows.append(item)
 if not all(isinstance(x, list) and len(x) >= 2 and isinstance(x[0], str) for x in rows):
  return None, False
 keys = [x[0] for x in rows]
 return set(keys), len(keys) != len(set(keys))


def ragbench_leads(row):
 leads = []
 if not isinstance(row.get('question'), str) or not isinstance(row.get('documents'), list) or not isinstance(row.get('response'), str):
  leads.append('missing_or_nonstandard_question_documents_or_response')
 doc_keys, doc_dupes = pair_keys(row.get('documents_sentences'), nested=True)
 rsp_keys, rsp_dupes = pair_keys(row.get('response_sentences'))
 if doc_keys is None:
  leads.append('document_sentence_keys_not_checked')
 if rsp_keys is None:
  leads.append('response_sentence_keys_not_checked')
 if doc_dupes:
  leads.append('duplicate_document_sentence_key')
 if rsp_dupes:
  leads.append('duplicate_response_sentence_key')
 items = row.get('sentence_support_information')
 if not isinstance(items, list):
  leads.append('support_information_not_list')
 else:
  for item in items:
   if not isinstance(item, dict):
    leads.append('support_information_item_not_object')
    continue
   key = item.get('response_sentence_key')
   if rsp_keys is not None and (not isinstance(key, str) or key not in rsp_keys):
    if isinstance(key, str) and key.endswith('.') and key[:-1] in rsp_keys:
     leads.append('support_response_key_matches_without_trailing_period')
    else:
     leads.append('support_response_key_unresolved')
   keys = item.get('supporting_sentence_keys')
   if not isinstance(keys, list):
    leads.append('support_document_keys_not_list')
   elif doc_keys is not None:
    for k in keys:
     if isinstance(k, str) and k in doc_keys:
      continue
     if isinstance(k, str) and k in NON_DOCUMENT_MARKERS:
      leads.append('support_non_document_marker')
     elif isinstance(k, str) and k.endswith('.') and k[:-1] in doc_keys:
      leads.append('support_document_key_matches_without_trailing_period')
     else:
      leads.append('support_document_key_unresolved')
 unsupported = row.get('unsupported_response_sentence_keys')
 if not isinstance(unsupported, list):
  leads.append('unsupported_response_keys_not_list')
 elif rsp_keys is not None:
  for key in unsupported:
   if isinstance(key, str) and key in rsp_keys:
    continue
   if isinstance(key, str) and key.endswith('.') and key[:-1] in rsp_keys:
    leads.append('unsupported_response_key_matches_without_trailing_period')
   else:
    leads.append('unsupported_response_key_unresolved')
 return sorted(set(leads))


def main():
 if OUT.exists():
  raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE + 3 * 1024**3:
  raise RuntimeError('less than 38 GiB free before starting')
 OUT.mkdir(parents=True)
 state = {'status': 'verifying_sources', 'rows': 0}
 save(OUT / 'status.json', state)
 begin = time.monotonic()
 try:
  source_list = sources()
  for src in source_list:
   if sha(ROOT / src['path']) != src['sha256']:
    raise ValueError('source digest mismatch: ' + src['path'])
  counts, per_source = Counter(), []
  for src in source_list:
   pf = pq.ParquetFile(ROOT / src['path'])
   path = OUT / (src['name'] + '.review.jsonl.gz')
   raw = path.open('wb')
   compressed = gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=4, mtime=0)
   writer = io.TextIOWrapper(compressed, encoding='utf8', newline='\n')
   local = Counter()
   try:
    for batch in pf.iter_batches(batch_size=64):
     for row in batch.to_pylist():
      row_index = local['rows']
      if src['name'].startswith('ragtruth'):
       flags = ragtruth_leads(row)
       grouping = {'normalized_context_representation_sha256': norm_hash(row.get('context'))}
      else:
       flags = ragbench_leads(row)
       grouping = {'normalized_documents_representation_sha256': norm_hash(row.get('documents'))}
      record = {'operation_candidate': 'judge', 'review_task': 'check_response_against_provided_material',
       'source_id': src['source_id'], 'source_revision': src['revision'], 'source_path': src['path'],
       'source_sha256': src['sha256'], 'source_split': 'train', 'source_row_index_zero_based': row_index,
       'source_record_id': row.get('id'), 'source_license_claim': src['license_claim'],
       'source_annotation_status': src['origin_annotation'], 'grouping_leads': grouping,
       'structural_review_leads': flags, 'semantic_status': 'not_reviewed',
       'rights_status': 'not_cleared', 'training_ready': False, 'usable_as_final_test': False,
       'source_record': row}
      writer.write(json.dumps(record, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
      local['rows'] += 1
      if flags:
       local['rows_with_structural_lead'] += 1
       for flag in flags:
        local['lead/' + flag] += 1
      if local['rows'] % 1000 == 0:
       if shutil.disk_usage(ROOT).free < RESERVE:
        raise RuntimeError('35 GiB free-space reserve reached')
       state.update(status='staging', source=src['name'], source_rows=local['rows'],
                    rows=counts['rows'] + local['rows'])
       save(OUT / 'status.json', state)
       print(json.dumps(state), flush=True)
   finally:
    writer.close()
    raw.close()
   if local['rows'] != pf.metadata.num_rows:
    raise ValueError('Parquet row count mismatch: ' + src['name'])
   counts.update(local)
   per_source.append({**src, 'counts': dict(local), 'file': path.name, 'bytes': path.stat().st_size,
                      'sha256_output': sha(path)})
   print('SOURCE ' + json.dumps(per_source[-1]), flush=True)
  manifest = {'status': 'source_grounded_judge_review_staging_not_training_data',
   'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.monotonic()-begin,1),
   'counts': dict(counts), 'sources': per_source,
   'ragtruth_source_manifest_sha256': sha(RAGTRUTH), 'ragbench_recovered_manifest_sha256': sha(RAGBENCH),
   'script_sha256': sha(Path(__file__)),
   'field_mapping': {'ragtruth_processed_train': {'question': 'source_record.query', 'material': 'source_record.context',
      'response': 'source_record.output', 'source_feedback': 'source_record.hallucination_labels'},
     'ragbench': {'question': 'source_record.question', 'material': 'source_record.documents',
      'response': 'source_record.response', 'source_feedback': 'source_record.sentence_support_information'}},
   'limits': ['Only three explicitly named train files were opened, not validation or test files.',
    'Source answer spans and model annotations are not SFT token-gradient spans, gold labels, or verified explanations.',
    'Offset and key checks are structural leads only; no semantic correctness follows. Recognized non-document markers are reported separately; period-removable keys are not automatically changed.',
    'An exact normalized context/documents hash is only a duplicate lead; no cross-source or translation isolation is achieved.',
    'All records remain review candidates, not approved training data or final test examples.',
    'Source-card statements do not settle component rights, privacy or redistribution.',
    'Some documents are very long; no silent truncation or content-level deduplication has been performed.']}
  save(OUT / 'manifest.json', manifest)
  save(OUT / 'status.json', manifest)
  print('COMPLETE ' + json.dumps(dict(counts)), flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted', error=str(exc), traceback=traceback.format_exc())
  save(OUT / 'status.json', state)
  raise


if __name__ == '__main__':
 main()
