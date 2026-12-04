#!/usr/bin/env python3
"""Make group-quarantined, reference-blind reviewer indices for source candidates."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,io,json,shutil,unicodedata

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SRC=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
DEST=ROOT/'outputs/data_audits/real_process_blind_review_20261120_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
RESERVE=35*1024**3
PARTS=('harmless-base','helpful-base','helpful-online','helpful-rejection-sampled')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def key(s):return hashlib.sha256(norm(s).encode('utf8')).hexdigest()
def read(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def out(path,rs):
 with path.open('xb') as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
   with io.TextIOWrapper(gz,encoding='utf8',newline='\n') as w:
    for r in rs:w.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def order(seed,sid):return hashlib.sha256((seed+'|'+sid).encode('utf8')).hexdigest()

def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists; refusing overwrite')
 if shutil.disk_usage(ROOT).free<RESERVE+1024**3:raise RuntimeError('disk reserve unavailable')
 m=json.loads((SRC/'manifest.json').read_text(encoding='utf8'))
 for filename,expected in m['files'].items():
  if sha(SRC/filename)!=expected:raise ValueError('candidate file checksum mismatch: '+filename)
 requests=list(read(SRC/'requests_unreviewed.jsonl.gz'))
 leads=list(read(SRC/'overlap_leads.jsonl.gz'))
 # Only compare IDs; never use source annotations to prioritize or decide quality.
 ref_ids=[r['sample_id'] for r in read(SRC/'source_annotations_unverified.jsonl.gz')]
 if [r['sample_id'] for r in requests]!=ref_ids or [r['sample_id'] for r in leads]!=ref_ids:
  raise ValueError('candidate/reference/leads alignment mismatch')
 if len(set(ref_ids))!=len(ref_ids):raise ValueError('duplicate candidate ID')
 if any(r.get('semantic_review_status')!='not_reviewed' for r in requests):raise ValueError('unexpected review status')
 by_id={r['sample_id']:r for r in requests}
 hh_groups={r['source_group_sha256'] for r in requests if r['source']=='Anthropic/hh-rlhf'}
 co_groups={r['source_group_sha256'] for r in requests if r['source']=='grammarly/coedit'}
 hh_hit=set(); checkfiles=[]
 prior_history={x['path']:x.get('sha256') for x in m['history'] if x.get('status')=='checked'}
 for part in PARTS:
  p=ROOT/f'data/raw/hh_rlhf/{part}/train.jsonl.gz';hit=set();count=0
  for r in read(p):
   for field in ('chosen','rejected'):
    v=r.get(field)
    if not isinstance(v,str):continue
    prefix,sep,_=v.rpartition('\n\nAssistant:')
    if sep and prefix.strip():
     count+=1;k=key(prefix)
     if k in hh_groups:hit.add(k)
  hh_hit.update(hit)
  digest=sha(p)
  if prior_history.get(str(p.relative_to(ROOT)))!=digest:raise ValueError('source train changed since prior audit')
  checkfiles.append({'path':str(p.relative_to(ROOT)),'sha256':digest,
    'valid_prefixes_checked':count,'exact_candidate_groups_hit':len(hit)})
 co=ROOT/'data/raw/coedit/train.jsonl';co_hit=set();n=0
 with co.open(encoding='utf8') as f:
  for line in f:
   if not line.strip():continue
   v=json.loads(line).get('src')
   if isinstance(v,str) and v.strip():
    n+=1;k=key(v)
    if k in co_groups:co_hit.add(k)
 source_overlap=hh_hit|co_hit
 digest=sha(co)
 if prior_history.get(str(co.relative_to(ROOT)))!=digest:raise ValueError('coedit train changed since prior audit')
 checkfiles.append({'path':str(co.relative_to(ROOT)),'sha256':digest,
   'valid_requests_checked':n,'exact_candidate_groups_hit':len(co_hit)})
 risky_groups={by_id[r['sample_id']]['source_group_sha256'] for r in leads
               if r['status']=='overlap_lead_quarantine'} | source_overlap
 eligible=[r for r in requests if r['source_group_sha256'] not in risky_groups]
 quarantined=[r for r in requests if r['source_group_sha256'] in risky_groups]
 qgroups=defaultdict(set);egroups=defaultdict(set);totals=Counter();eligible_counts=Counter()
 for r in requests:totals[r['adapted_operation_to_review']]+=1
 for r in eligible:
  o=r['adapted_operation_to_review'];eligible_counts[o]+=1;egroups[o].add(r['source_group_sha256'])
 for r in quarantined:qgroups[r['adapted_operation_to_review']].add(r['source_group_sha256'])
 if set(r['source_group_sha256'] for r in eligible)&set(r['source_group_sha256'] for r in quarantined):
  raise ValueError('group appears in both buckets')
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 def review_row(r):
  return {'sample_id':r['sample_id'],'source_group_sha256':r['source_group_sha256'],
   'candidate_operation':r['adapted_operation_to_review'],'review_status':'not_started',
   'reviewer_id':None,'language_and_domain_competence':None,'observed_operations':[],
   'task_and_source_fit':None,'criteria_and_constraints':[],'claim_evidence_pairs':[],
   'conclusion_or_acceptable_choices':None,'reasoning_and_tradeoff':None,
   'change_and_preservation':None,'format':None,'abstention_or_missing_information':None,
   'rights_privacy':None,'external_sources_and_dates':[],'overall_decision':None,'notes':None}
 for label in ('a','b'):
  sorted_rows=sorted(eligible,key=lambda r:(order('blind-review-'+label+'-20261120-v1',r['sample_id']),r['sample_id']))
  out(STAGE/f'reviewer_{label}_empty_index.jsonl.gz',(review_row(r) for r in sorted_rows))
 out(STAGE/'overlap_group_quarantine_index.jsonl.gz',({'sample_id':r['sample_id'],
    'source_group_sha256':r['source_group_sha256'],'candidate_operation':r['adapted_operation_to_review'],
    'status':'requires_overlap_review'} for r in quarantined))
 out(STAGE/'source_train_exact_overlap_groups.jsonl.gz',({'source_group_sha256':g,
    'status':'normalized_source_train_exact_prefix_or_request'} for g in sorted(source_overlap)))
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'empty_blind_queues_not_reviewed_not_frozen',
  'script_sha256':sha(Path(__file__)),'candidate_manifest_sha256':sha(SRC/'manifest.json'),
  'candidate_total_by_operation':dict(totals),'no_match_queue_by_operation':dict(eligible_counts),
  'no_match_unique_groups_by_operation':{k:len(v) for k,v in egroups.items()},
  'quarantined_count':len(quarantined),'quarantined_unique_groups_by_operation':{k:len(v) for k,v in qgroups.items()},
  'source_train_exact_hh_groups':len(hh_hit),'source_train_exact_coedit_groups':len(co_hit),
  'source_train_checks':checkfiles,'reviewers_completed':0,
  'reviewer_queue_meaning':'Two independently ordered empty forms over the same no-match group set; not evidence that two people have reviewed them.',
  'warnings':['Unmatched is limited to the recorded text checks, not proof of independence.',
   'One history hit quarantines every candidate in that source group; hit may be a generic phrase.',
   'RAGTruth is a source train split and CoEdIT/HH partitions may have prior project exposure.',
   'All candidate quality, reference correctness, license, privacy and expert/human review are pending.',
   'The indices are internal and some source content may be sensitive; no review result is approved automatically.']}
 manifest['files']={x.name:sha(x) for x in STAGE.glob('*.gz')}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print('DONE',json.dumps({'no_match':dict(eligible_counts),'quarantined':len(quarantined),
  'hh_exact_groups':len(hh_hit),'coedit_exact_groups':len(co_hit)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
