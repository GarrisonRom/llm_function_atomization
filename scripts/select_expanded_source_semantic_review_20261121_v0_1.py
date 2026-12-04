#!/usr/bin/env python3
"""Select additional train-side examples for direct, item-level AI review.

This quota-based selection is not an approval or a proportionate sample.
It deliberately excludes held-out items and IDs already in existing reviews.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / 'outputs/data_audits'
BASE = AUDITS / 'functional_atoms_v0_10_2/broad_process_inventory_v0_1'
QUEUE = BASE / 'review_queue.jsonl.gz'
DEST = AUDITS / 'expanded_source_direct_review_20261121_v0_1'
SEED = 'expanded-train-source-direct-review-20261121-v1'
MAX_CHARS = 9000
# (pool, exact recorded source, operation hint, number). The source language
# field and function hint are not assumed to be correct.
QUOTAS = (
 ('master_v0.9.1', 'cnn_dailymail_1_0_subset_v0_7', 'produce', 1),
 ('master_v0.9.1', 'tydiqa_primary', 'produce', 2),
 ('master_v0.9.1', 'dolly_15k', 'produce', 1),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'produce', 1),
 ('master_v0.10.1', 'anli', 'judge', 1),
 ('master_v0.9.1', 'vitaminc_train_subset', 'judge', 1),
 ('master_v0.9.1', 'halueval_mirror', 'judge', 1),
 ('master_v0.10.1', 'scifact', 'judge', 1),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'judge', 1),
 ('natural_decision_candidates', 'HuggingFaceH4/ultrachat_200k', 'choose', 1),
 ('master_v0.9.1', 'oasst1', 'choose', 1),
 ('master_v0.9.1', 'ultrafeedback', 'choose', 1),
 ('master_v0.9.1', 'halueval_mirror', 'choose', 1),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'choose', 1),
 ('master_v0.9.1', 'coedit', 'change', 2),
 ('master_v0.9.1', 'commitpackft_python', 'change', 1),
 ('master_v0.10.1', 'squad', 'change', 1),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'change', 1),
)


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
   h.update(b)
 return h.hexdigest()


def main():
 if DEST.exists():
  raise FileExistsError(DEST)
 base = json.loads((BASE / 'summary.json').read_text(encoding='utf8'))
 if sha(QUEUE) != base['queue_sha256']:
  raise ValueError('queue checksum mismatch')
 old = set()
 old_files = []
 for p in sorted(AUDITS.glob('**/reviews.jsonl')):
  old_files.append({'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p)})
  with p.open(encoding='utf8') as f:
   for line in f:
    if line.strip():
     try:
      obj = json.loads(line)
     except json.JSONDecodeError:
      continue
     if isinstance(obj, dict) and obj.get('sample_id'):
      old.add(obj['sample_id'])
 by = {q[:3]: [] for q in QUOTAS}
 with gzip.open(QUEUE, 'rt', encoding='utf8') as f:
  for line in f:
   row = json.loads(line)
   s = row['stratum']
   key = (s.get('pool'), s.get('source_dataset'), s.get('operation_or_hint'))
   if key not in by or row['sample_id'] in old:
    continue
   if s.get('source_candidate_split') != 'candidate_train':
    continue
   record = row.get('original_record')
   if not isinstance(record, dict):
    continue
   if len(json.dumps(record, ensure_ascii=False)) > MAX_CHARS:
    continue
   by[key].append(row)
 selected = []
 seen_groups = set()
 for pool, dataset, op, n in QUOTAS:
  choices = sorted(by[(pool, dataset, op)], key=lambda r: (
      hashlib.sha256((SEED + '|' + r['sample_id']).encode('utf8')).hexdigest(), r['sample_id']))
  chosen = []
  for r in choices:
   g = r['stratum'].get('recorded_group_digest')
   if not g or g in seen_groups:
    continue
   selected.append(r)
   chosen.append(r)
   seen_groups.add(g)
   if len(chosen) == n:
    break
  if len(chosen) != n:
   raise ValueError('insufficient candidates for ' + repr((pool, dataset, op)))
 DEST.mkdir(parents=True)
 out = DEST / 'selected_records.jsonl'
 out.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in selected), encoding='utf8')
 manifest = {'status': 'selected_not_yet_semantically_reviewed',
  'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
  'source_queue_sha256': sha(QUEUE), 'source_summary_sha256': sha(BASE / 'summary.json'),
  'script_sha256': sha(Path(__file__)), 'old_review_files': old_files,
  'max_serialized_record_characters': MAX_CHARS,
  'selection': 'hash ranking within explicit quotas, after prior-ID and group exclusions',
  'quotas': QUOTAS, 'selected': len(selected), 'selected_sha256': sha(out),
  'selected_by_operation_hint': dict(Counter(r['stratum']['operation_or_hint'] for r in selected)),
  'limitations': ['This selection comes from a capped prior queue, not the whole corpus.',
   'The length restriction and quotas prevent estimating a population error rate.',
   'Source labels and language fields may be wrong. These are not held-out test examples.',
   'Old-ID exclusion is limited to parseable local reviews.jsonl files.']}
 (DEST / 'selection_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'selected': len(selected), 'by_operation_hint': manifest['selected_by_operation_hint']}))


if __name__ == '__main__':
 main()
