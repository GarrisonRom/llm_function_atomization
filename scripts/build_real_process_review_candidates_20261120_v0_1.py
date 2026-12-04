#!/usr/bin/env python3
"""Build quarantined review candidates, never an accepted or frozen test set.

Sources: RAGTruth's existing train file, HH-RLHF source tests, CoEdIT source
validation. Inputs and source annotations are separated. The output is private
project review material and requires rights, semantic, group and leakage review.
No generated task or upstream preference is treated as ground truth.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import unicodedata

sys.path.insert(0,'/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
import pyarrow.parquet as pq

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
DEST=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
STAGE=DEST.with_name(DEST.name+'.partial')
RESERVE=35*1024**3
HISTORY=[
 'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl',
 'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl',
 'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
 'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
 'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
 'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_train.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_validation.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_validation.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_train.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_validation.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/known_candidate_train_prompt_review.jsonl.gz',
 'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review/unlinked_review_only.jsonl.gz',
 'data/processed/natural_function_holdout/double_review_pack_v0.1_candidates/requests_only.jsonl.gz',
 'data/raw/coedit/train.jsonl',
] + [f'data/raw/hh_rlhf/{p}/train.jsonl.gz' for p in
     ('harmless-base','helpful-base','helpful-online','helpful-rejection-sampled')]
FIELDS={'input','prompt','target','reference','conversation','messages','src','tgt','chosen','rejected'}
SKIP={'role','instruction','id','sample_id','type','operation','language','domain','source_label'}
TRACE_CAP=12

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def exact(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def anchors(s):
 w=s.split()
 if len(w)<13:return set()
 d=len(w)-13
 return {hashlib.blake2b(' '.join(w[i:i+13]).encode('utf8'),digest_size=8).hexdigest()
         for i in {0,d//4,d//2,3*d//4,d}}
def nested_texts(v):
 if isinstance(v,str):
  if v.strip():yield v
 elif isinstance(v,list):
  for z in v:yield from nested_texts(z)
 elif isinstance(v,dict):
  for k,z in v.items():
   if k not in SKIP:yield from nested_texts(z)
def rows(path):
 opener=gzip.open if path.suffix=='.gz' else open
 with opener(path,'rt',encoding='utf8') as f:
  for n,line in enumerate(f):
   if line.strip():yield n,json.loads(line)
def output(path,records):
 with path.open('xb') as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
   with io.TextIOWrapper(gz,encoding='utf8',newline='\n') as w:
    for r in records:w.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def source_verify(rel,meta_rel,format_type):
 path=ROOT/rel
 meta=json.loads((ROOT/meta_rel).read_text(encoding='utf8'))
 if format_type=='list':
  relative=str(path.relative_to((ROOT/meta_rel).parent))
  expected={x['path']:x['sha256'] for x in meta['files']}.get(relative)
 else:
  relative=str(path.relative_to((ROOT/meta_rel).parent))
  expected=(meta['files'].get(relative) or {}).get('sha256')
 observed=sha(path)
 if not expected or observed!=expected:raise ValueError('source checksum mismatch '+rel)
 return observed
def identity(name,digest,row):return f'{name}:{digest[:12]}:{row}'
def group(s):return exact(norm(s))
def base(sid,source,split,op,grp,row):
 return {'sample_id':sid,'source':source,'source_split':split,'source_row_index':row,
  'adapted_operation_to_review':op,'source_group_sha256':grp,
  'semantic_review_status':'not_reviewed','rights_status':'pending_source_and_constituent_rights',
  'historical_independence_status':'not_established'}

def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists; refuse overwrite')
 if shutil.disk_usage(ROOT).free<RESERVE+1024**3:raise RuntimeError('disk reserve unavailable')
 specs=[('ragtruth','data/raw/ragtruth_processed/data/train-00000-of-00001.parquet','data/raw/ragtruth_processed/SOURCE.json','dict'),
        ('coedit','data/raw/coedit/validation.jsonl','data/raw/coedit/SOURCE.json','list')]
 for p in ('harmless-base','helpful-base','helpful-online','helpful-rejection-sampled'):
  specs.append(('hh_'+p,f'data/raw/hh_rlhf/{p}/test.jsonl.gz','data/raw/hh_rlhf/SOURCE.json','list'))
 dig={name:source_verify(path,meta,kind) for name,path,meta,kind in specs}
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 requests=[]; refs=[]; bad=Counter(); counts=Counter()
 rag=ROOT/specs[0][1]
 idx=-1
 for batch in pq.ParquetFile(rag).iter_batches(batch_size=128):
  for row in batch.to_pylist():
   idx+=1
   q,c,a=(row.get(x) for x in ('query','context','output'))
   if not all(isinstance(x,str) and x.strip() for x in (q,c,a)):
    bad['ragtruth_missing_fields']+=1;continue
   sid=identity('ragtruth_train',dig['ragtruth'],idx)
   item=base(sid,'wandb/RAGTruth-processed','train','judge',group(c),idx)
   item.update({'source_id':row.get('id'),'source_task_type':row.get('task_type'),
    'adaptation':'Ask for claim-level grounding assessment against supplied source; original source generated the answer.',
    'original_user_query':q,'source_context':c,'response_to_assess':a,
    'suggested_request':'Assess the response against the supplied context. Identify supported, contradicted, and insufficiently supported claims, citing the relevant source text.'})
   requests.append(item)
   refs.append({'sample_id':sid,'upstream_annotation_unverified':{
    'hallucination_labels':row.get('hallucination_labels'),
    'hallucination_labels_processed':row.get('hallucination_labels_processed'),
    'quality':row.get('quality')},'reference_status':'not_reviewed'})
   counts['ragtruth_train_judge']+=1
 co=ROOT/specs[1][1]
 for idx,row in rows(co):
  s,t=row.get('src'),row.get('tgt')
  if not all(isinstance(x,str) and x.strip() for x in (s,t)):
   bad['coedit_missing_fields']+=1;continue
  sid=identity('coedit_validation',dig['coedit'],idx)
  item=base(sid,'grammarly/coedit','validation','change',group(s),idx)
  item.update({'source_id':row.get('_id'),'source_task_type':row.get('task'),
    'source_request':s,'adaptation':'Original editing request retained verbatim; suitability and original state must be reviewed.'})
  requests.append(item);refs.append({'sample_id':sid,'source_target_unverified':t,'reference_status':'not_reviewed'})
  counts['coedit_validation_change']+=1
 for part in ('harmless-base','helpful-base','helpful-online','helpful-rejection-sampled'):
  name='hh_'+part
  for idx,row in rows(ROOT/f'data/raw/hh_rlhf/{part}/test.jsonl.gz'):
   chosen,rejected=row.get('chosen'),row.get('rejected')
   if not all(isinstance(x,str) for x in (chosen,rejected)):
    bad[name+'_missing_fields']+=1;continue
   pc,sep,ac=chosen.rpartition('\n\nAssistant:')
   pr,sep2,ar=rejected.rpartition('\n\nAssistant:')
   if not sep or not sep2 or pc!=pr or not pc.strip() or not ac.strip() or not ar.strip():
    bad[name+'_unmatched_or_empty']+=1;continue
   sid=identity('hh_'+part+'_test',dig[name],idx)
   flip=int(hashlib.sha256(('review-v1|'+sid).encode()).hexdigest()[-1],16)%2
   a,b=(ac,ar) if flip==0 else (ar,ac)
   item=base(sid,'Anthropic/hh-rlhf','test','choose',group(pc),idx)
   item.update({'source_partition':part,'conversation':pc,'candidate_a':a,'candidate_b':b,
    'adaptation':'Pair comparison created from source responses; upstream preference is not exposed or a complete decision rationale.',
    'suggested_request':'Compare both responses against the conversation. Explain relevant criteria and tradeoffs; identify a tie or insufficient information when appropriate.'})
   requests.append(item);refs.append({'sample_id':sid,'source_preferred_candidate_unverified':'A' if flip==0 else 'B',
                                     'reference_status':'not_reviewed'})
   counts[name+'_choose']+=1
 print('CANDIDATES_READ',len(requests),dict(counts),'INVALID',dict(bad),flush=True)
 if len(requests)!=len(refs) or len({x['sample_id'] for x in requests})!=len(requests):
  raise ValueError('candidate ID or alignment failure')
 # Index only substantive original content. Task instructions are deliberately excluded.
 ex=defaultdict(list); an=defaultdict(list); short=0
 keys={'judge':('source_context','response_to_assess'),
       'choose':('conversation','candidate_a','candidate_b'), 'change':('source_request',)}
 for i,r in enumerate(requests):
  for field in keys[r['adapted_operation_to_review']]:
   val=norm(r[field]);ex[exact(val)].append((i,field))
   aa=anchors(val)
   if not aa:short+=1
   for a in sorted(aa):an[a].append((i,field))
 leads=defaultdict(list); match_ids=set(); observed=Counter(); history_manifest=[]
 for rel in HISTORY:
  path=ROOT/rel
  if not path.is_file():history_manifest.append({'path':rel,'status':'missing'});continue
  n=0;hit=set(); digest=sha(path)
  request_only='/final_test/requests' in rel or 'requests_only' in rel
  for line,row in rows(path):
   if not isinstance(row,dict):continue
   allowed=('input','prompt','conversation','messages') if request_only else sorted(FIELDS)
   for field in allowed:
    if field not in row:continue
    for val in nested_texts(row[field]):
     n+=1; nv=norm(val)
     candidates=[('exact',exact(nv),ex.get(exact(nv),()))]
     candidates += [('anchor13',a,an.get(a,())) for a in sorted(anchors(nv))]
     for typ,key,hits in candidates:
      for i,cfield in hits:
       hit.add(i);match_ids.add(i)
       if len(leads[i])<TRACE_CAP:
        entry={'history_path':rel,'history_line_index':line,'history_field':field,
               'candidate_field':cfield,'kind':typ,'match_hash':key}
        if entry not in leads[i]:leads[i].append(entry)
  history_manifest.append({'path':rel,'sha256':digest,'texts_checked':n,
                           'candidate_count_with_lead':len(hit),'status':'checked'})
  observed['history_texts_checked']+=n
  print('HISTORY_CHECKED',rel,n,len(hit),flush=True)
 output(STAGE/'requests_unreviewed.jsonl.gz',requests)
 output(STAGE/'source_annotations_unverified.jsonl.gz',refs)
 output(STAGE/'overlap_leads.jsonl.gz',({'sample_id':r['sample_id'],
    'status':'overlap_lead_quarantine' if i in match_ids else 'no_match_under_limited_check',
    'trace':leads.get(i,[])} for i,r in enumerate(requests)))
 group_counts=Counter((r['source'],r['source_group_sha256']) for r in requests)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'quarantined_candidates_not_frozen_not_gold', 'script_sha256':sha(Path(__file__)),
  'candidate_counts':dict(counts),
  'invalid_counts':dict(bad),'unique_source_groups':len(group_counts),
  'groups_with_multiple_candidates':sum(n>1 for n in group_counts.values()),
  'candidates_with_overlap_lead':len(match_ids),'candidate_fields_shorter_than_13_words':short,
  'history_texts_checked':observed['history_texts_checked'],'history':history_manifest,
  'source_files':[{'name':n,'path':p,'sha256':dig[n],'metadata_path':m} for n,p,m,_ in specs],
  'files':{f:sha(STAGE/f) for f in ('requests_unreviewed.jsonl.gz','source_annotations_unverified.jsonl.gz','overlap_leads.jsonl.gz')},
  'matching':'NFKC + casefold + whitespace folding; full text SHA256 and five 13-word BLAKE2b-64 anchors per field; trace cap 12. Hash matches are leads, not confirmed duplicates.',
  'warnings':['RAGTruth source train is not an upstream holdout and could overlap previous experiments.',
   'HH preference and RAGTruth annotations are source labels, not reviewed rationales.',
   'CoEdIT validation and HH tests may have been used in project history; verify before use.',
   'No exact/anchor hit does not establish semantic, translation, group or pretraining independence.',
   'Source rights, privacy, task fit, gold references and score contracts have not been reviewed.',
   'Source conversations may contain sensitive or offensive content.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:
  json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 if DEST.exists():raise FileExistsError('destination appeared while building')
 STAGE.rename(DEST)
 print('DONE',str(DEST),json.dumps({'candidates':len(requests),'overlap_leads':len(match_ids),
       'history_texts_checked':observed['history_texts_checked']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
