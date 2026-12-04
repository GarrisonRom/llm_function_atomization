#!/usr/bin/env python3
"""Create no-match SWE review forms and a separate fixed calibration partition."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,io,json,shutil
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SRC=ROOT/'data/processed/natural_function_holdout/swe_change_review_v0.1_quarantine'
DEST=ROOT/'outputs/data_audits/swe_change_review_partition_20261120_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:
   if l.strip():yield json.loads(l)
def out(p,rows):
 with p.open('xb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
   with io.TextIOWrapper(z,encoding='utf8',newline='\n') as w:
    for r in rows:w.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def order(seed,s):return hashlib.sha256((seed+'|'+s).encode()).hexdigest()
def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists')
 if shutil.disk_usage(ROOT).free<36*1024**3:raise RuntimeError('disk reserve unavailable')
 m=json.loads((SRC/'manifest.json').read_text(encoding='utf8'))
 for name,d in m['files'].items():
  if sha(SRC/name)!=d:raise ValueError('source hash mismatch '+name)
 req=list(read(SRC/'issues_unreviewed.jsonl.gz'));leads=list(read(SRC/'overlap_leads.jsonl.gz'))
 if [x['sample_id'] for x in req]!=[x['sample_id'] for x in leads]:raise ValueError('alignment failure')
 eligible=[r for r,l in zip(req,leads) if l['status']=='no_match_under_limited_check']
 blocked=[r for r,l in zip(req,leads) if l['status']!='no_match_under_limited_check']
 # Reserve every eligible issue from one repository as calibration so repository-level
 # overlap is not silently introduced by calibration selection.
 eligible_repos={r['repository_group'] for r in eligible}
 if 'mwaskom/seaborn' not in eligible_repos:raise ValueError('calibration repository unavailable')
 cal=[r for r in eligible if r['repository_group']=='mwaskom/seaborn']
 protected=[r for r in eligible if r['repository_group']!='mwaskom/seaborn']
 if {r['repository_group'] for r in cal}&{r['repository_group'] for r in protected}:raise ValueError('repository partition failure')
 def form(r):return {'sample_id':r['sample_id'],'source_id':r['source_id'],'repository_group':r['repository_group'],
  'review_status':'not_started','reviewer_id':None,'source_and_license':None,'original_state':None,
  'required_change':None,'preservation_constraints':None,'tests_and_coverage':None,
  'overlap':None,'decision':None,'notes':None}
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 out(STAGE/'calibration_empty_index.jsonl.gz',(form(r) for r in sorted(cal,key=lambda r:order('cal-v1',r['sample_id']))))
 for a in ('a','b'):
  out(STAGE/f'protected_reviewer_{a}_empty_index.jsonl.gz',
   (form(r) for r in sorted(protected,key=lambda r:order('protected-'+a+'-v1',r['sample_id']))))
 out(STAGE/'overlap_lead_index.jsonl.gz',(form(r) for r in blocked))
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'unreviewed_not_frozen',
  'script_sha256':sha(Path(__file__)),'source_manifest_sha256':sha(SRC/'manifest.json'),
  'calibration_repository':'mwaskom/seaborn','calibration_records':len(cal),
  'protected_candidate_records':len(protected),'protected_repositories':dict(Counter(r['repository_group'] for r in protected)),
  'overlap_lead_records':len(blocked),'reviewers_completed':0,
  'warnings':['Calibration repository is separated from the protected issue queue but may occur in other project data.',
   'File-level separation is procedural, not access control.',
   'Source license, repository code at base commit, history isolation and test execution remain unverified.',
   'No-match is a limited text comparison and not a proof of independence.']}
 manifest['files']={p.name:sha(p) for p in STAGE.glob('*.gz')}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print('DONE',json.dumps({'calibration':len(cal),'protected':len(protected),'overlap':len(blocked)}),flush=True)
if __name__=='__main__':main()
