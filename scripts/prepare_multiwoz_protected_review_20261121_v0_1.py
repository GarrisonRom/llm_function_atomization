#!/usr/bin/env python3
"""Prepare two empty reviewer queues for screened source-dialogue candidates."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / 'outputs/data_audits/multiwoz22_entity_overlap_screen_20261121_v0_1'
DEST = ROOT / 'outputs/data_audits/multiwoz22_protected_review_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(reviewer, value):
    return hashlib.sha256(('multiwoz22-empty-review-20261121-v1|' + reviewer + '|' + value).encode()).hexdigest()


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('review package exists')
    manifest = json.loads((SCREEN / 'manifest.json').read_text(encoding='utf8'))
    path = SCREEN / 'protected_entity_screen_index.jsonl'
    if sha(path) != manifest['output_sha256']:
        raise ValueError('overlap index checksum mismatch')
    records = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    eligible = [r for r in records if r['entity_overlap_status'] == 'no_shared_exact_entity_match']
    quarantine = [r for r in records if r['entity_overlap_status'] != 'no_shared_exact_entity_match']
    if len({r['dialogue_id'] for r in records}) != len(records):
        raise ValueError('duplicate dialogue groups')
    STAGE.mkdir(parents=True, exist_ok=False)
    for reviewer in ('reviewer_a','reviewer_b'):
        with (STAGE / (reviewer + '_empty_index.jsonl')).open('x', encoding='utf8') as f:
            for record in sorted(eligible, key=lambda r:(rank(reviewer,r['dialogue_id']),r['dialogue_id'])):
                row = {'reviewer_id':reviewer,'dialogue_id':record['dialogue_id'],
                       'source_file':record['source_file'],'source_array_index_0based':record['source_array_index_0based'],
                       'screen_status':record['entity_overlap_status'], 'review_status':'not_started',
                       'language_competence':'not_recorded', 'potential_operations':[],
                       'real_decision_object_and_context':'not_recorded',
                       'candidate_set_and_origin':'not_recorded', 'explicit_hard_soft_changed_constraints':'not_recorded',
                       'judge_claims_and_allowed_evidence':'not_recorded',
                       'change_original_goal_and_protected_content':'not_recorded',
                       'ambiguous_unknown_or_multiple_valid_outcomes':'not_recorded',
                       'source_response_or_reference_is_correct':'not_reviewed',
                       'independent_scoring_contract':'not_recorded',
                       'history_and_near_duplicate_checks':'pending', 'rights_privacy':'pending',
                       'proposed_action':'not_recorded'}
                f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    with (STAGE / 'quarantine_index.jsonl').open('x',encoding='utf8') as f:
        for record in sorted(quarantine,key=lambda r:r['dialogue_id']):
            f.write(json.dumps(record,ensure_ascii=False,sort_keys=True)+'\n')
    result = {'created_utc':datetime.now(timezone.utc).isoformat(),
       'status':'empty_review_queues_not_test_tasks_not_independent_human_review',
       'source_dialogues_unassigned_to_reviewers':len(eligible),'quarantined_entity_overlap_leads':len(quarantine),
       'independent_reviews_completed':0,'eligible_means':'No match to the explicitly enumerated entity rule only.',
       'input_screen_manifest_sha256':sha(SCREEN/'manifest.json'), 'script_sha256':sha(Path(__file__)),
       'files_sha256':{p.name:sha(p) for p in STAGE.glob('*.jsonl')},
       'warnings':['The two files are empty alternative orderings for two humans; no reviews have occurred.',
                   'A dialogue is a source group, not necessarily a suitable task or a single item.',
                   'No-match does not prove novel content, clean rights/privacy, or separation from training/dev.',
                   'Protected dialogue text has undergone the limited automated entity screen described in the input manifest.']}
    with (STAGE/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    STAGE.rename(DEST)
    print(json.dumps({'review_index':len(eligible),'quarantined':len(quarantine),'reviewers_completed':0}))


if __name__ == '__main__':
    main()
