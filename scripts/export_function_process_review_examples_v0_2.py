#!/usr/bin/env python3
"""Export a small, explicitly annotated review preview from the fixed queue."""
from pathlib import Path
import hashlib
import json

ROOT=Path.cwd()
SOURCE=ROOT/'data/processed/gradient_process_candidates/v0.2_human_feedback_review/review_queue.jsonl'
OUTPUT=ROOT/'outputs/data_audits/functional_atoms_v0_10_2/function_process_candidate_audit_v0_2/review_examples.jsonl'
NOTES={
 'helpsteer3:preference/train:18146:choose': 'An annotator prefers the answer that asks for clarification and criticizes an irrelevant example; this is a comparison of two answers, not a multi-option plan-selection task.',
 'helpsteer3:preference/train:34653:choose': 'Ambiguous user intent; annotators disagree in preference direction. The overall score is a tie, not a unique correct choice.',
 'helpsteer3:feedback/train:12525:judge_response1': 'Annotators disagree about whether a vague prompt calls for clarification only or for a range of examples. Preserve opinions rather than choosing one as an established fact.',
 'helpsteer3:feedback/train:36525:judge_response1': 'The prompt is German and the feedback is English. Annotators differ on how much confirmation the response should give.',
 'helpsteer3:edit/train:12733:change': 'This is a math question and falls outside the intended real-world judgment/choice emphasis. It shows why source-level inclusion alone is insufficient; exclude it from the proposed focused subset.',
}

def main():
 if OUTPUT.exists():raise FileExistsError('Preview already exists')
 rows={}
 for line in SOURCE.open(encoding='utf8'):
  x=json.loads(line)
  sid=x['candidate']['sample_id']
  if sid in NOTES:
   rows[sid]={'candidate':x['candidate'],'preview_note':NOTES[sid],
              'preview_note_origin':'assistant_observation_not_independent_human_review',
              'status':'unreviewed_candidate'}
 if set(rows)!=set(NOTES):raise ValueError('Preview items missing from fixed review queue')
 OUTPUT.parent.mkdir(parents=True,exist_ok=True)
 with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
  for sid in NOTES:
   f.write(json.dumps(rows[sid],ensure_ascii=False)+'\n')
 print('PREVIEW_EXPORTED',len(rows),OUTPUT.stat().st_size,hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
