#!/usr/bin/env python3
"""Create unlabelled review materials from pre-partitioned WikiEdits pages.

This does not invent edit requests or create test answers. Review forms contain
both source revisions for reviewers; model-facing inputs and after-texts remain
in separate files. All suitability, rights and reference decisions are pending.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip,hashlib,io,json,shutil,sys
sys.path.insert(0,'/root/.cache/uv/archive-v0/QQYzai_Y8gSYkfqS')
import pyarrow.parquet as pq

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SOURCE=ROOT/'data/raw/wikiedits_multigec_quarantine_20261120_v0_3_recovered/wikiedits_multi_gec.parquet'
PART=ROOT/'outputs/data_audits/wikiedits_page_partition_20261120_v0_1'
DEST=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
STAGE=DEST.with_name(DEST.name+'.partial')
EXPECTED='eddfa760c48d4c248709a6e7e842eb87d1fee426956c50baf4c56912be10029b'
RESERVE=35*1024**3

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def out(path,rows):
 with path.open('xb') as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as z:
   with io.TextIOWrapper(z,encoding='utf8',newline='\n') as f:
    for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
def rank(seed,sid):return hashlib.sha256((seed+'|'+sid).encode()).hexdigest()

def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination or staging exists')
 if shutil.disk_usage(ROOT).free<RESERVE+1024**3:raise RuntimeError('disk reserve unavailable')
 if sha(SOURCE)!=EXPECTED:raise ValueError('source hash mismatch')
 pm=json.loads((PART/'manifest.json').read_text(encoding='utf8'))
 indices={}
 for part,name in [('calibration','calibration_index.jsonl.gz'),('protected','protected_index.jsonl.gz'),('quarantine','quarantine_index.jsonl.gz')]:
  p=PART/name
  if sha(p)!=pm['files'][name]:raise ValueError('partition checksum mismatch '+name)
  indices[part]=list(read(p))
 if indices['quarantine']:raise ValueError('quarantined metadata requires a separate review path')
 allidx=[r for x in indices.values() for r in x]
 idx={str(r['source_index']):(part,r) for part,rs in indices.items() for r in rs}
 if len(idx)!=len(allidx):raise ValueError('duplicate source index')
 if {r['page_group'] for r in indices['calibration']}&{r['page_group'] for r in indices['protected']}:
  raise ValueError('shared page group')
 pf=pq.ParquetFile(SOURCE)
 wanted=['index','language','text','correction']
 if not set(wanted)<=set(pf.schema_arrow.names):raise ValueError('source fields missing')
 records={};invalid=[];seen=set()
 for batch in pf.iter_batches(columns=wanted,batch_size=256):
  for source in batch.to_pylist():
   key=str(source['index'])
   if key in seen:raise ValueError('duplicate source record '+key)
   seen.add(key)
   if key not in idx:raise ValueError('source absent in metadata '+key)
   part,meta=idx[key]
   if str(source['language'])!=meta['source_language_as_declared']:raise ValueError('language mismatch '+key)
   if not all(isinstance(source[k],str) and source[k].strip() for k in ('text','correction')):
    invalid.append({'sample_id':meta['sample_id'],'source_partition':part,'reason':'missing_or_empty_source_revision'});continue
   records[key]=(part,meta,source)
 if seen!=set(idx):raise ValueError('metadata source mismatch')
 def pair(meta,source):
  return {'sample_id':meta['sample_id'],'source_index':meta['source_index'],
   'language_as_declared':meta['source_language_as_declared'],'page_group':meta['page_group'],
   'source_revision_url':meta['source_revision_url'],'before':source['text'],'after':source['correction'],
   'source_edit_instruction':None,'review_status':'not_started','rights_status':'pending',
   'independence_status':'not_established','accepted_test':False}
 protected=[pair(meta,source) for _,(part,meta,source) in sorted(records.items()) if part=='protected']
 calibration=[pair(meta,source) for _,(part,meta,source) in sorted(records.items()) if part=='calibration']
 def form(r):
  return {**r,'reviewer_id':None,'language_competence':None,'candidate_operation_if_appropriate':None,
    'source_has_original_instruction':False,'proposed_project_instruction_if_justified':None,
    'task_is_clear_and_nontrivial':None,'editing_target_and_boundary':None,'must_preserve':None,
    'source_after_correct_and_sufficient':None,'unsupported_additions_or_lost_content':None,
    'other_acceptable_answers':None,'format_and_context':None,'evidence_quotes':[],
    'external_fact_check':None,'rights_privacy_review':None,'history_overlap_review':None,
    'reviewer_decision':None,'notes':None}
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 out(STAGE/'calibration_source_pairs_unreviewed.jsonl.gz',calibration)
 out(STAGE/'protected_before_only.jsonl.gz',({'sample_id':r['sample_id'],'before':r['before'],
     'language_as_declared':r['language_as_declared'],'page_group':r['page_group'],
     'source_edit_instruction':None,'candidate_status':'unreviewed_not_a_test'} for r in protected))
 out(STAGE/'protected_after_unverified.jsonl.gz',({'sample_id':r['sample_id'],'after':r['after'],
     'reference_status':'unverified_upstream_edit_not_gold'} for r in protected))
 for who in ('a','b'):
  ordered=sorted(protected,key=lambda r:(rank('wikiedits-reviewer-'+who+'-20261120-v1',r['sample_id']),r['sample_id']))
  out(STAGE/('reviewer_'+who+'_empty_forms.jsonl.gz'),(form(r) for r in ordered))
 out(STAGE/'invalid_source_index.jsonl.gz',invalid)
 summary={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'review_forms_only_not_accepted_tests',
   'source_sha256':EXPECTED,'partition_manifest_sha256':sha(PART/'manifest.json'),
   'script_sha256':sha(Path(__file__)),'source_records':len(seen),'invalid_records':len(invalid),
   'calibration_source_pairs':len(calibration),'protected_source_pairs':len(protected),
   'protected_by_language':dict(Counter(r['language_as_declared'] for r in protected)),
   'reviewers_completed':0,'original_instructions_present':False,
   'notes':['An actual Wikipedia edit is a revision pair; it is not an original user request or verified correction.',
    'Two blank forms do not count as independent reviews.',
    'Before/after separation is procedural rather than access control.',
    'Source component rights, privacy, quality, and cross-source independence remain unresolved.',
    'Do not expose source after-text to evaluated systems and do not freeze the unreviewed pack.']}
 summary['files']={p.name:sha(p) for p in STAGE.glob('*.gz')}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print('REVIEW_PACK',json.dumps({'calibration':len(calibration),'protected':len(protected),'invalid':len(invalid)}),flush=True)

if __name__=='__main__':main()
