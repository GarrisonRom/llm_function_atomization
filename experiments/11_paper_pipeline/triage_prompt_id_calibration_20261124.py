#!/usr/bin/env python3
"""Flag internally inconsistent or directive-only ID-cited calibration checks."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'outputs/data_audits/matched_natural_controls_prompt_id_calibration_20261124_v4'
OUT = ROOT / 'outputs/data_audits/matched_natural_controls_prompt_id_triage_20261124_v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    status = json.loads((DATA / 'status.json').read_text(encoding='utf-8'))
    source = DATA / 'records.jsonl'
    if status['status'] != 'complete_calibration_only' or digest(source) != status['records_sha256']:
        raise ValueError('calibration incomplete or hash mismatch')
    rows = [json.loads(line) for line in source.open(encoding='utf-8')]
    if len(rows) != status['counts']['calls']:
        raise ValueError('call count differs')
    statuses = defaultdict(list)
    issues = []
    seen = set()
    for row in rows:
        key = (row['sample_id'], row['call_index'])
        if key in seen:
            raise ValueError('duplicate answer/call ID')
        seen.add(key)
        if not row['validation']['valid']:
            issues.append({'type': 'invalid_call', 'sample_id': row['sample_id'], 'operation': row['operation'],
                'call_index': row['call_index'], 'reason': row['validation']['error']})
            continue
        pieces = {p['id']: p['text'] for p in row['input_pieces']}
        payload = row['validation']['parsed']
        checks = payload.get('reviews', payload.get('checks', []))
        for index, check in enumerate(checks):
            refs = [check['reference_id']] if 'reference_id' in check else check['reference_ids']
            for ref in refs:
                statuses[(row['sample_id'], ref)].append({'call_index': row['call_index'],
                    'call_kind': row['call_kind'], 'status': check['status'], 'reason': check['reason'],
                    'reference_ids_in_check': refs})
            # The first actual prompt piece is a task instruction in these candidate
            # templates. A sole citation is a review lead, not automatically an error.
            if check['evidence_ids'] and set(check['evidence_ids']) == {'I0000'}:
                issues.append({'type': 'only_first_prompt_piece_cited', 'sample_id': row['sample_id'],
                    'operation': row['operation'], 'call_index': row['call_index'], 'check_index': index,
                    'reference_ids': refs, 'status': check['status'], 'evidence_text': pieces['I0000'],
                    'reason': check['reason']})
    for (sample_id, ref), opinions in sorted(statuses.items()):
        if {'supported', 'contradicted'}.issubset({o['status'] for o in opinions}):
            issues.append({'type': 'opposing_statuses_same_reference_id', 'sample_id': sample_id,
                'reference_id': ref, 'opinions': opinions})
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'issues.jsonl'
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for issue in issues:
            f.write(json.dumps(issue, ensure_ascii=False, separators=(',', ':')) + '\n')
    summary = {'status': 'complete_triage_leads_not_semantic_accuracy',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'calibration_records_sha256': digest(source),
        'calibration_status_sha256': digest(DATA / 'status.json'), 'counts': dict(Counter(i['type'] for i in issues)),
        'answers_with_at_least_one_flag': len({i['sample_id'] for i in issues}),
        'selected_answers': status['selected_answers'], 'issues_sha256': digest(path), 'script_sha256': digest(Path(__file__)),
        'limitations': ['a multi-reference global check may assign one status to several different subclaims',
            'citing only the first task instruction is a lead, not necessarily an incorrect judgment',
            'no flag does not establish semantic validity', 'diagnostic cases are selected from prior failures']}
    (OUT / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
