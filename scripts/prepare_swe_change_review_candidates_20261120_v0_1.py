#!/usr/bin/env python3
"""Prepare issue-only SWE review candidates with limited history overlap leads."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip,hashlib,io,json,shutil,sys,unicodedata
sys.path.insert(0,'/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
import pyarrow.parquet as pq
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SRC=ROOT/'data/raw/swe_bench_verified_quarantine_20261120_v0_3/test.parquet'
HISTORY_MANIFEST=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine/manifest.json'
DEST=ROOT/'data/processed/natural_function_holdout/swe_change_review_v0.1_quarantine'
STAGE=DEST.with_name(DEST.name+'.partial')
FIELDS={'input','prompt','target','reference','conversation','messages','src','tgt','chosen','rejected'}
SKIP={'role','instruction','id','sample_id','type','operation','language','domain','source_label'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def exact(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def anchors(s):
 w=s.split()
 if len(w)<13:return set()
 d=len(w)-13
 return {hashlib.blake2b(' '.join(w[i:i+13]).encode(),digest_size=8).hexdigest() for i in {0,d//4,d//2,3*d//4,d}}
def texts(v):
 if isinstance(v,str):
  if v.strip():yield v
 elif isinstance(v,list):
  for x in v:yield from texts(x)
 elif isinstance(v,dict):
  for k,x in v.items():
   if k not in SKIP:yield from texts(x)
def read(p):
 op=gzip.open if p.suffix=='.gz' else open
 with op(p,'rt',encoding='utf8') as f:
  for i,l in enumerate(f):
   if l.strip():yield i,json.loads(l)
def out(p,rs):
 with p.open('xb') as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as z:
   with io.TextIOWrapper(z,encoding='utf8',newline='\n') as f:
    for r in rs:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists')
 if shutil.disk_usage(ROOT).free<36*1024**3:raise RuntimeError('disk reserve unavailable')
 sm=json.loads((SRC.parent/'manifest.json').read_text(encoding='utf8'))
 if sha(SRC)!=sm['sha256']:raise ValueError('source hash mismatch')
 # No patch, test patch, test scripts, gold labels or source answers are read.
 cols=['instance_id','repo','base_commit','problem_statement','created_at','version']
 rows=pq.read_table(SRC,columns=cols).to_pylist()
 if len(rows)!=500 or len({x['instance_id'] for x in rows})!=len(rows):raise ValueError('unexpected source records')
 requests=[];byex=defaultdict(list);byan=defaultdict(list);missing=[]
 for i,r in enumerate(rows):
  if not all(isinstance(r.get(k),str) and r[k].strip() for k in ('instance_id','repo','base_commit','problem_statement')):
   missing.append(i);continue
  item={'sample_id':'swe_verified:'+sm['sha256'][:12]+':'+str(i),'source_id':r['instance_id'],
   'source_row_index':i,'source':'SWE-bench/SWE-bench_Verified','source_split':'test',
   'candidate_operation':'change','repository':r['repo'],'base_commit':r['base_commit'],
   'problem_statement':r['problem_statement'],'created_at':str(r.get('created_at')),
   'version':r.get('version'),'repository_group':r['repo'],
   'semantic_review_status':'not_reviewed','rights_status':'dataset_and_repository_rights_pending',
   'independence_status':'not_established','base_code_status':'not_retrieved',
   'execution_status':'not_executed'}
  requests.append(item);n=norm(r['problem_statement']);byex[exact(n)].append(item['sample_id'])
  for a in sorted(anchors(n)):byan[a].append(item['sample_id'])
 print('ISSUES_READ',len(requests),'MISSING',len(missing),flush=True)
 historical=json.loads(HISTORY_MANIFEST.read_text(encoding='utf8'))['history']
 leads=defaultdict(list);checks=[];ntext=0
 for h in historical:
  rel=h['path'];p=ROOT/rel
  if h['status']!='checked' or not p.exists():checks.append({'path':rel,'status':'missing'});continue
  d=sha(p)
  if d!=h['sha256']:raise ValueError('historical file changed: '+rel)
  request_only='/final_test/requests' in rel or 'requests_only' in rel
  allowed=('input','prompt','conversation','messages') if request_only else sorted(FIELDS)
  hit=set();count=0
  for line,row in read(p):
   if not isinstance(row,dict):continue
   for field in allowed:
    if field not in row:continue
    for val in texts(row[field]):
     count+=1;n=norm(val);e=exact(n)
     matches=[('exact',e,byex.get(e,()))]+[('anchor13',a,byan.get(a,())) for a in sorted(anchors(n))]
     for typ,k,ids in matches:
      for sid in ids:
       hit.add(sid)
       if len(leads[sid])<12:
        lead={'history_path':rel,'history_line_index':line,'history_field':field,'kind':typ,'match_hash':k}
        if lead not in leads[sid]:leads[sid].append(lead)
  ntext+=count;checks.append({'path':rel,'sha256':d,'texts_checked':count,'candidates_with_leads':len(hit),'status':'checked'})
  print('HISTORY',rel,count,len(hit),flush=True)
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 out(STAGE/'issues_unreviewed.jsonl.gz',requests)
 out(STAGE/'overlap_leads.jsonl.gz',({'sample_id':r['sample_id'],
  'status':'overlap_lead_quarantine' if r['sample_id'] in leads else 'no_match_under_limited_check',
  'trace':leads.get(r['sample_id'],[])} for r in requests))
 out(STAGE/'reviewer_a_empty_index.jsonl.gz',({'sample_id':r['sample_id'],'repository_group':r['repository_group'],
  'review_status':'not_started','source_and_license':None,'original_state':None,'required_change':None,
  'preservation_constraints':None,'tests_and_coverage':None,'overlap':None,'decision':None,'notes':None}
  for r in sorted(requests,key=lambda x:hashlib.sha256(('review-a|'+x['sample_id']).encode()).hexdigest())))
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'issue_only_candidates_not_gold_not_frozen',
  'script_sha256':sha(Path(__file__)),'source_file_sha256':sha(SRC),'records':len(requests),
  'repositories':dict(Counter(r['repository'] for r in requests)),'missing_required_rows':missing,
  'candidates_with_overlap_leads':len(leads),'history_texts_checked':ntext,'history_checks':checks,
  'warnings':['A candidate issue is not a verified change task or independent test.',
   'Base code, gold patches, repository licenses and executable tests not accessed or verified.',
   'Lack of text match does not prove repository-level, semantic or pretraining independence.',
   'Repository groups must be considered when designing training/test isolation.']}
 m['files']={p.name:sha(p) for p in STAGE.glob('*.gz')}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print('DONE',json.dumps({'records':len(requests),'leads':len(leads),'history_texts':ntext}),flush=True)
if __name__=='__main__':main()
