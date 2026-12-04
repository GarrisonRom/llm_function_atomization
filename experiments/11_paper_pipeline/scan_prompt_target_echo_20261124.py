#!/usr/bin/env python3
"""Flag complete reference text appearing in the task prompt; keep all records."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/gradient_process_candidates/matched_natural_controls_20261123_v0_1'
OUT = ROOT / 'outputs/data_audits/matched_natural_prompt_echo_20261124_v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def main():
    source = DATA / 'candidate_views.jsonl'
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    if digest(source) != manifest['candidate_views_sha256']:
        raise ValueError('candidate hash differs')
    rows = [json.loads(line) for line in source.open(encoding='utf-8')]
    if len(rows) != manifest['rows'] or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('candidate count or IDs invalid')
    counts, groups, flagged = Counter(), {}, []
    for row in rows:
        op = row['operation']
        counts[op + '/answers'] += 1
        x, y = norm(row['prompt']), norm(row['target'])
        if not y:
            counts[op + '/empty_target'] += 1
            continue
        pos = x.find(y)
        if pos >= 0:
            counts[op + '/full_reference_in_prompt'] += 1
            groups.setdefault(op, set()).add(row['context_group'])
            flagged.append({'sample_id': row['sample_id'], 'context_group': row['context_group'],
                'operation': op, 'match_start_normalized_char': pos, 'target_normalized_char_length': len(y),
                'status': 'needs_context_review_reference_may_be_copied', 'training_approval': False})
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'flagged.jsonl'
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for item in flagged:
            f.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    summary = {'status': 'complete_flags_only_no_data_deleted', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'counts': dict(counts), 'flagged_context_groups_by_operation': {k: len(v) for k, v in groups.items()},
        'candidate_sha256': digest(source), 'candidate_manifest_sha256': digest(DATA / 'manifest.json'),
        'flagged_sha256': digest(path), 'script_sha256': digest(Path(__file__)),
        'limitations': ['exact complete normalized substring only; partial and paraphrased echoes can be missed',
            'a previous assistant response can legitimately appear in conversation history',
            'the scope is these 300 candidate views, not all project datasets',
            'flags require context review and do not approve any remaining item']}
    (OUT / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
