#!/usr/bin/env python3
"""Select readable calibration cases without retaining protected responses."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_audits/natural_holdout_20261120'
INDEX = BASE / 'frozen_candidate_indices_v0_2/calibration_ids.jsonl'
QUEUE = BASE / 'independent_review_batch_v0_1/semantic_review_queue.jsonl.gz'
DEST = BASE / 'calibration_assistant_review_v0_1'
SEED = 'holdout-calibration-assistant-review-20261120-v1'
CUES = ('change', 'judge', 'choose', 'produce')
MAX_CHARS, EACH = 5000, 4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(sid):
    return hashlib.sha256((SEED + '|' + sid).encode()).hexdigest()


def main():
    with INDEX.open(encoding='utf8') as f:
        ids = {r['sample_id']: r for r in map(json.loads, f)}
    if len(ids) != 100:
        raise ValueError('unexpected calibration size')
    # Iterate the existing file but never retain or inspect protected responses.
    rows = {}
    with gzip.open(QUEUE, 'rt', encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            if row['sample_id'] in ids:
                rows[row['sample_id']] = row
    if set(rows) != set(ids):
        raise ValueError('calibration id mismatch')
    selected, rejected = [], Counter()
    for cue in CUES:
        available = sorted((sid for sid in ids if ids[sid]['assignment_cue_only'] == cue),
                           key=lambda sid: (rank(sid), sid))
        for sid in available:
            if ids[sid]['prior_reference_exposed_to_assistant']:
                rejected[cue + '/previously_seen'] += 1
                continue
            row = rows[sid]
            if len(row['task']) + len(row['source_response']) > MAX_CHARS:
                rejected[cue + '/too_long'] += 1
                continue
            selected.append(row)
            if sum(x['assignment_cue_only'] == cue for x in selected) == EACH:
                break
        if sum(x['assignment_cue_only'] == cue for x in selected) != EACH:
            raise ValueError('insufficient reviewable examples for ' + cue)
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST / 'selected_queue.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'status': 'calibration_only_assistant_review_pending',
               'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
               'selected_records': len(selected), 'per_assignment_cue': EACH,
               'combined_input_response_char_limit': MAX_CHARS,
               'rejected_before_quotas': dict(rejected), 'index_sha256': sha(INDEX),
               'source_queue_sha256': sha(QUEUE), 'script_sha256': sha(Path(__file__).resolve()),
               'selected_sha256': sha(DEST / 'selected_queue.jsonl'),
               'limitations': ['Calibration records only; not a blind test sample.',
                   'Length filtering and small size prevent population quality inference.',
                   'Keyword cues are not confirmed function labels.',
                   'Assistant review does not replace independent human and expert review.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('CALIBRATION_REVIEW_PREPARED', len(selected), flush=True)


if __name__ == '__main__':
    main()
