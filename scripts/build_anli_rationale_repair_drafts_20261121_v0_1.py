#!/usr/bin/env python3
"""Prepare four conditional strict-text ANLI reference repair drafts."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/data_audits/anli_rationale_direct_review_20261121_v0_1'
DEST=ROOT/'data/processed/anli_rationale_repair_drafts_20261121_v0_1'
DRAFTS={
 'anli:plain_text/train_r2-00000-of-00001.parquet:39944':
  ('In the middle of 1984 a Brazilian company',
   'The premise places the company in operation in 1984 but does not say when it was founded. It could have been founded before the 1980s or during that decade.'),
 'anli:plain_text/train_r2-00000-of-00001.parquet:40526':
  ('known for many AKB48 related show',
   'Being known for work on shows does not establish how many Japanese variety shows the host personally knows about.'),
 'anli:plain_text/train_r3-00000-of-00001.parquet:13188':
  ('she might do better',
   'Saying that a pupil might do better is comparative and does not establish that her current school performance is poor.'),
 'anli:plain_text/train_r3-00000-of-00001.parquet:8541':
  ('could later increase to up to 300,000',
   'The passage gives a possible future upper level of 300,000, not a definite production amount; it discusses the plant rather than production by a dealer.'),
}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 if DEST.exists():raise FileExistsError(DEST)
 manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
 if sha(SOURCE/'reviews.jsonl')!=manifest['reviews_sha256']:raise ValueError('review checksum mismatch')
 rows={r['original_record']['sample_id']:r for r in
       (json.loads(x) for x in (SOURCE/'selected_records.jsonl').read_text(encoding='utf8').splitlines() if x)}
 reviews={r['sample_id']:r for r in
          (json.loads(x) for x in (SOURCE/'reviews.jsonl').read_text(encoding='utf8').splitlines() if x)}
 result=[]
 for sid,(anchor,why) in DRAFTS.items():
  if sid not in rows or reviews[sid]['finding']!='revise_candidate':raise ValueError('missing reviewed case '+sid)
  source=rows[sid]['original_record']
  if anchor not in source['input']['premise']:raise ValueError('anchor missing '+sid)
  result.append({'source_sample_id':sid,'operation':'judge','original_input':source['input'],
   'original_reference':source['reference'],'proposed_reference':{'label':'neutral',
    'evidence_quote':anchor,'rationale':why},
   'assumed_contract':'Strict inference from given premise; neutral means not entailed and not contradicted.',
   'acceptable_alternatives':['Different wording with the same distinction; label may require reconsideration if the inference contract permits broader pragmatic assumptions.'],
   'status':'single_assistant_conditional_draft_not_training_approved','usable_as_final_test':False})
 DEST.mkdir(parents=True);p=DEST/'proposed_repairs.jsonl'
 p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in result),encoding='utf8')
 out={'status':'conditional_repair_drafts_not_accepted_dataset','created_utc':datetime.now(timezone.utc).isoformat(),
  'records':len(result),'label_counts':dict(Counter(x['proposed_reference']['label'] for x in result)),
  'selection_sha256':sha(SOURCE/'selected_records.jsonl'),'review_sha256':sha(SOURCE/'reviews.jsonl'),
  'repairs_sha256':sha(p),'script_sha256':sha(Path(__file__)),
  'limitations':['The same assistant reviewed and drafted these corrections; no independent adjudication has occurred.',
   'The strict-text entailment contract is provisional and can affect the appropriate label.',
   'Historical candidate training material is not suitable as an independent final test.',
   'Source rights and privacy are not cleared; original records were not altered.']}
 (DEST/'manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'drafts':len(result),'label_counts':out['label_counts']}))


if __name__=='__main__':main()
