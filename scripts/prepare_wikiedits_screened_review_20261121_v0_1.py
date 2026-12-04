#!/usr/bin/env python3
"""Make empty review indices for WikiEdits after the limited before-text screen.

Indices reference the pre-existing source review forms by sample_id; this
script does not open protected after-texts and does not accept any sample.
"""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json

ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'outputs/data_audits/wikiedits_before_history_screen_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/wikiedits_screened_review_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(who,sid):return hashlib.sha256(('wikiedits-screened-review-20261121-v1|'+who+'|'+sid).encode()).hexdigest()
def write_gz(path,records):
 with path.open('xb') as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as z:
   with io.TextIOWrapper(z,encoding='utf8',newline='\n') as f:
    for row in records:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('screened review output exists')
 m=json.loads((SCREEN/'manifest.json').read_text(encoding='utf8'))
 path=SCREEN/'protected_before_screen_index.jsonl'
 if sha(path)!=m['output_sha256']:raise ValueError('screen index hash mismatch')
 rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
 if len({x['sample_id'] for x in rows})!=len(rows):raise ValueError('duplicate sample IDs')
 candidates=[x for x in rows if x['status']=='no_match_by_this_screen']
 quarantine=[x for x in rows if x['status']=='page_group_quarantine_lead']
 if len(candidates)+len(quarantine)!=len(rows):raise ValueError('unknown screening status')
 if {x['page_group'] for x in candidates}&{x['page_group'] for x in quarantine}:
  raise ValueError('page group not quarantined consistently')
 STAGE.mkdir(parents=True,exist_ok=False)
 for who in ('a','b'):
  ordered=sorted(candidates,key=lambda x:(rank(who,x['sample_id']),x['sample_id']))
  def form(x):
   return {'sample_id':x['sample_id'],'page_group':x['page_group'],'language_as_declared':x['language_as_declared'],
     'reviewer_id':'reviewer_'+who,'review_status':'not_started','history_screen':'no_match_by_this_screen',
     'exact_before_group_sha256':x['exact_before_group_sha256'],
     'language_competence':'not_recorded','source_has_original_instruction':False,
     'candidate_task_instruction':'not_recorded','target_change_and_scope':'not_recorded',
     'facts_and_content_to_preserve':'not_recorded','source_after_reference_quality':'not_reviewed',
     'acceptable_alternatives_or_uncertainty':'not_recorded','evidence_and_conflicts':'not_recorded',
     'rights_privacy':'pending','additional_overlap_review':'pending','decision':'not_recorded'}
  write_gz(STAGE/('reviewer_'+who+'_empty_index.jsonl.gz'),(form(x) for x in ordered))
 write_gz(STAGE/'quarantine_index.jsonl.gz',quarantine)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
   'status':'empty_review_indices_not_accepted_tests',
   'review_index_records':len(candidates),'review_index_page_groups':len({x['page_group'] for x in candidates}),
   'quarantined_records':len(quarantine),'quarantined_page_groups':len({x['page_group'] for x in quarantine}),
   'independent_reviews_completed':0,
   'source_review_form_lookup':'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine/reviewer_{a,b}_empty_forms.jsonl.gz by sample_id',
   'source_screen_manifest_sha256':sha(SCREEN/'manifest.json'),'script_sha256':sha(Path(__file__)),
   'files_sha256':{p.name:sha(p) for p in STAGE.glob('*.gz')},
   'warnings':['Only index files are made; no reviewer has filled or confirmed them.',
               'Upstream source edit is not a user instruction, verified answer, or necessarily a suitable task.',
               'No-match applies only to the limited screen and does not establish full independence, privacy, license or quality.',
               'Protected after-texts are accessed only later by assigned reviewers, not by this script.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'candidate_indices':len(candidates),'quarantined':len(quarantine),'human_reviews':0}))


if __name__=='__main__':main()
