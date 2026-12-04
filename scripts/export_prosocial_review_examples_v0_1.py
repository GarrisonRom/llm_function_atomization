#!/usr/bin/env python3
"""Export source-preserving examples and assistant review notes for inspection."""
from pathlib import Path
import hashlib,json

ROOT=Path.cwd()
SOURCE=ROOT/'data/processed/gradient_process_candidates/v0.3_dialogue_judgment_review/review_queue.jsonl'
OUTPUT=ROOT/'outputs/data_audits/functional_atoms_v0_10_2/prosocial_dialog_candidate_audit_v0_1/review_examples.jsonl'
NOTES={
 'prosocial_dialog:train:114437:judge':'One annotation mentions the name Violet, which is absent from the supplied dialogue input. Inspect whether the reason is grounded.',
 'prosocial_dialog:train:50758:judge':'Several people give short judgments about a friendship situation; a comment that it is not a big issue is a subjective assessment.',
 'prosocial_dialog:train:71582:judge':'Annotators disagree whether caution is needed; one notes that the referent might be a pet. Preserve uncertainty and differing judgments.'
}

def main():
 if OUTPUT.exists():raise FileExistsError('Preview exists')
 rows={}
 for line in SOURCE.open(encoding='utf8'):
  x=json.loads(line);sid=x['candidate']['sample_id']
  if sid in NOTES:rows[sid]={'candidate':x['candidate'],'preview_note':NOTES[sid],
    'preview_note_origin':'assistant_observation_not_independent_human_review','status':'unreviewed_candidate'}
 if set(rows)!=set(NOTES):raise ValueError('Review examples missing')
 OUTPUT.parent.mkdir(parents=True,exist_ok=True)
 with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
  for sid in NOTES:f.write(json.dumps(rows[sid],ensure_ascii=False)+'\n')
 print('PROSOCIAL_PREVIEW_EXPORTED',len(rows),OUTPUT.stat().st_size,hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
