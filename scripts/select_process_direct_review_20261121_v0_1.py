#!/usr/bin/env python3
"""Select additional training-side process examples for direct AI reading."""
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
DEST = AUDITS / 'process_source_direct_review_20261121_v0_1'
SEED = 'process-source-direct-review-20261121-v1'
MAX_CHARS = 6500
QUOTAS = (
 ('natural_decision_candidates', 'OpenAssistant/oasst1', 'choose', 3),
 ('natural_decision_candidates', 'HuggingFaceH4/ultrachat_200k', 'choose', 3),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'judge', 4),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'choose', 4),
 ('helpsteer_source_views', 'nvidia/HelpSteer3', 'change', 4),
 ('master_v0.9.1', 'coedit', 'change', 4),
 ('master_v0.9.1', 'halueval_mirror', 'judge', 2),
 ('master_v0.10.1', 'scifact', 'judge', 2),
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
 summary = json.loads((BASE / 'summary.json').read_text(encoding='utf8'))
 if sha(QUEUE) != summary['queue_sha256']:
  raise ValueError('queue checksum mismatch')
 seen = set()
 old_files = []
 for path in sorted(AUDITS.glob('**/reviews.jsonl')):
  old_files.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)})
  with path.open(encoding='utf8') as f:
   for line in f:
    try:
     row = json.loads(line)
    except json.JSONDecodeError:
     continue
    if isinstance(row, dict) and isinstance(row.get('sample_id'), str):
     seen.add(row['sample_id'])
 by = {q[:3]: [] for q in QUOTAS}
 with gzip.open(QUEUE, 'rt', encoding='utf8') as f:
  for line in f:
   row = json.loads(line)
   s = row['stratum']
   key = (s.get('pool'), s.get('source_dataset'), s.get('operation_or_hint'))
   if key not in by or row['sample_id'] in seen or s.get('source_candidate_split') != 'candidate_train':
    continue
   if not isinstance(row.get('original_record'), dict) or len(json.dumps(row['original_record'], ensure_ascii=False)) > MAX_CHARS:
    continue
   by[key].append(row)
 selected, groups = [], set()
 availability = {}
 for pool, dataset, operation, num in QUOTAS:
  key = (pool, dataset, operation)
  candidates = sorted(by[key], key=lambda r: (hashlib.sha256((SEED+'|'+r['sample_id']).encode()).hexdigest(), r['sample_id']))
  availability['|'.join(key)] = len(candidates)
  n = 0
  for row in candidates:
   group = row['stratum'].get('recorded_group_digest')
   if not group or group in groups:
    continue
   selected.append(row)
   groups.add(group)
   n += 1
   if n == num:
    break
  if n != num:
   raise ValueError('insufficient candidates for ' + repr(key) + ': ' + str(n))
 DEST.mkdir(parents=True)
 out = DEST / 'selected_records.jsonl'
 out.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in selected), encoding='utf8')
 manifest = {'status': 'selected_not_yet_reviewed', 'created_utc': datetime.now(timezone.utc).isoformat(),
  'seed': SEED, 'source_queue_sha256': sha(QUEUE), 'source_summary_sha256': sha(BASE / 'summary.json'),
  'previous_review_files': old_files, 'quotas': QUOTAS, 'max_characters': MAX_CHARS,
  'selection': 'seeded hash order within recorded pool/source/operation after previous-ID and group exclusions',
  'available_by_quota_before_group_exclusion': availability,
  'selected_by_operation_hint': dict(Counter(r['stratum']['operation_or_hint'] for r in selected)),
  'selected': len(selected), 'selected_sha256': sha(out), 'script_sha256': sha(Path(__file__)),
  'limitations': ['Selection comes from a capped prior queue, not the full source corpus.',
   'Quota and size restrictions mean this is not a proportionate sample.',
   'Recorded function and language labels may be wrong; all records are training-side candidates.',
   'Previous-ID exclusion covers only parseable local reviews.jsonl files.',
   'Selection does not imply semantic, privacy, rights or independent-test approval.']}
 (DEST / 'selection_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'selected': len(selected), 'by_operation': manifest['selected_by_operation_hint']}))


if __name__ == '__main__':
 main()
