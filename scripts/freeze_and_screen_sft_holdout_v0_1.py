#!/usr/bin/env python3
"""Partition the unreviewed candidate batch and add direct SFT overlap leads.

Only test requests are read. Outputs are provisional indices; no reference is
exposed here and no candidate is accepted as an independent gold test item.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'outputs/data_audits/natural_holdout_20261120/independent_review_batch_v0_1'
TRAIN_DIR = ROOT / 'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
TRAIN_MANIFEST = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/manifest.json'
DEST = ROOT / 'outputs/data_audits/natural_holdout_20261120/frozen_candidate_indices_v0_2'
SEED = 'candidate-partition-20261120-v0.1'
CUES = ('change', 'judge', 'choose', 'produce')
EXPOSED = {'ultrachat:test_sft:c18fd6e77395:15931', 'ultrachat:test_sft:c18fd6e77395:18400'}
CHAR_WIDTH, CANDIDATE_STRIDE, TRACE_LIMIT = 40, 20, 12


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def h64(s):
    return hashlib.blake2b(s.encode('utf8'), digest_size=8).digest()


def sample_rank(sid):
    return hashlib.sha256((SEED + '|' + sid).encode()).hexdigest()


def write_jsonl(path, rows):
    with path.open('x', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def main():
    bm = json.loads((BATCH / 'manifest.json').read_text(encoding='utf8'))
    tm = json.loads(TRAIN_MANIFEST.read_text(encoding='utf8'))
    request_file = BATCH / 'requests.jsonl.gz'
    if sha(request_file) != bm['output_sha256']['requests.jsonl.gz']:
        raise ValueError('candidate input hash mismatch')
    with gzip.open(request_file, 'rt', encoding='utf8') as f:
        requests = list(map(json.loads, f))
    by_id = {r['sample_id']: r for r in requests}
    if len(by_id) != 2100 or not EXPOSED <= by_id.keys():
        raise ValueError('candidate count, uniqueness or prior exposure mismatch')
    anchors, exact = defaultdict(list), defaultdict(list)
    no_char_anchor = 0
    for r in requests:
        sid = r['sample_id']
        s = norm(r['input'])
        exact[hashlib.sha256(s.encode()).digest()].append(sid)
        if len(s) < CHAR_WIDTH:
            no_char_anchor += 1
            continue
        starts = set(range(0, len(s) - CHAR_WIDTH + 1, CANDIDATE_STRIDE))
        starts.add(len(s) - CHAR_WIDTH)
        for i in starts:
            fragment = s[i:i + CHAR_WIDTH]
            anchors[h64(fragment)].append((sid, i, fragment))
    found = defaultdict(list)
    seen = defaultdict(set)
    history_counts = Counter()
    for split in ('candidate_train', 'candidate_validation'):
        path = TRAIN_DIR / (split + '.jsonl.gz')
        if sha(path) != tm['selection'][split]['sha256']:
            raise ValueError('history hash mismatch: ' + split)
        with gzip.open(path, 'rt', encoding='utf8') as f:
            for history in map(json.loads, f):
                history_counts[split] += 1
                for field in ('prompt', 'target'):
                    s = norm(history.get(field, ''))
                    for sid in exact.get(hashlib.sha256(s.encode()).digest(), ()):
                        key = (split, history['sample_id'], field, 'exact')
                        if key not in seen[sid]:
                            found[sid].append({'history_split': split, 'history_sample_id': history['sample_id'],
                                'field': field, 'kind': 'normalized_entire_string_exact'})
                            seen[sid].add(key)
                    # Match each candidate anchor at every character position in actual SFT input/target.
                    for j in range(max(0, len(s) - CHAR_WIDTH + 1)):
                        fragment = s[j:j + CHAR_WIDTH]
                        for sid, start, original in anchors.get(h64(fragment), ()):
                            if fragment != original:
                                continue
                            key = (split, history['sample_id'], field, '40char', start, j)
                            if key in seen[sid]:
                                continue
                            seen[sid].add(key)
                            found[sid].append({'history_split': split, 'history_sample_id': history['sample_id'],
                                'field': field, 'kind': 'candidate_40char_anchor_in_history',
                                'candidate_norm_start': start, 'history_norm_start': j,
                                'matching_normalized_text': fragment})
    calibration = set(EXPOSED)
    for cue in CUES:
        existing = sum(by_id[s]['review_assignment_cue'] == cue for s in calibration)
        ranked = sorted((r['sample_id'] for r in requests if r['review_assignment_cue'] == cue
                         and r['sample_id'] not in calibration), key=lambda sid: (sample_rank(sid), sid))
        calibration.update(ranked[:25-existing])
    if len(calibration) != 100:
        raise ValueError('calibration size mismatch')
    # Merely opening a source response marks those two as already exposed to development.
    cal_rows, protected_rows, lead_rows = [], [], []
    for r in sorted(requests, key=lambda x: x['sample_id']):
        sid = r['sample_id']
        item = {'sample_id': sid, 'assignment_cue_only': r['review_assignment_cue'],
                'prior_reference_exposed_to_assistant': sid in EXPOSED,
                'direct_sft_overlap_screen': 'quarantine_lead' if found.get(sid) else 'no_match_by_this_screen',
                'semantic_review': 'not_reviewed', 'approved_test': False}
        (cal_rows if sid in calibration else protected_rows).append(item)
        if found.get(sid):
            lead_rows.append({'sample_id': sid, 'total_match_events': len(found[sid]),
                              'saved_traces': found[sid][:TRACE_LIMIT], 'trace_cap': TRACE_LIMIT})
    DEST.mkdir(parents=True, exist_ok=False)
    write_jsonl(DEST / 'calibration_ids.jsonl', cal_rows)
    write_jsonl(DEST / 'protected_candidate_ids.jsonl', protected_rows)
    write_jsonl(DEST / 'direct_sft_overlap_leads.jsonl', lead_rows)
    summary = {
        'status': 'partitioned_unreviewed_candidates_not_an_accepted_test',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
        'calibration_candidates': len(cal_rows), 'protected_candidates': len(protected_rows),
        'candidate_reference_previously_exposed_to_assistant': len(EXPOSED),
        'direct_sft_overlap_lead_candidates': len(found),
        'direct_sft_overlap_leads_in_protected': sum(bool(found.get(x['sample_id'])) for x in protected_rows),
        'candidate_inputs_shorter_than_40_normalized_chars': no_char_anchor,
        'history_rows': dict(history_counts),
        'algorithm': {'normalization': 'NFKC + casefold + collapse whitespace',
            'candidate_anchor_width_characters': CHAR_WIDTH, 'candidate_stride_characters': CANDIDATE_STRIDE,
            'history_stride_characters': 1, 'hash': 'blake2b-64, then exact string verification',
            'fields': ['actual SFT prompt', 'actual SFT target'], 'trace_cap': TRACE_LIMIT},
        'source_batch_sha256': sha(BATCH / 'manifest.json'),
        'train_manifest_sha256': sha(TRAIN_MANIFEST), 'script_sha256': sha(Path(__file__).resolve()),
        'output_sha256': {p.name: sha(p) for p in DEST.glob('*.jsonl')},
        'limitations': [
            'A text match is a review lead and can be generic shared wording; it is not proof of leakage.',
            'No match is not proof of independence, especially for short inputs, paraphrases or other training histories.',
            'The 100/2000 partition is logical and file-based, not access-controlled.',
            'These records remain unreviewed and may be factually wrong or outside the research scope.',
            'Calibration contains two known previously exposed records and is not an unbiased sample.',
        ],
    }
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('SCREENED_AND_PARTITIONED', json.dumps({'calibration':len(cal_rows), 'protected':len(protected_rows),
          'with_leads':len(found), 'protected_with_leads':summary['direct_sft_overlap_leads_in_protected']}), flush=True)


if __name__ == '__main__':
    main()
