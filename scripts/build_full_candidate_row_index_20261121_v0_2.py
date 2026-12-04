#!/usr/bin/env python3
"""Index known train/development candidate pools without promoting any record.

Creates one source-addressed index entry per original record, and exact
recorded-key / canonical-input overlap leads. The latter are not semantic
near-duplicate conclusions. Protected/final test references are not opened.
"""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
import traceback
import unicodedata

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
BASE=ROOT/'outputs/data_audits'
OUT=BASE/'full_candidate_row_index_20261121_v0_2'
HIST=BASE/'historical_sft_quality_index_20261121_v0_1/records.jsonl'
RESERVE=35*1024**3


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()


def dump(path,obj):
 temp=path.with_name(path.name+'.tmp')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf8')
 os.replace(temp,path)


def scalar(v):
 return v if isinstance(v,(str,int,float,bool)) or v is None else None


def keys(row):
 value=row.get('group_keys') or []
 values=list(value) if isinstance(value,list) else []
 for k in ('context_group','prompt_group','content_group','source_group'):
  if isinstance(row.get(k),str) and row[k]: values.append(row[k])
 return sorted({x for x in values if isinstance(x,str) and x})


def canonical_hash(value):
 if value is None: return None
 text=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))
 text=' '.join(unicodedata.normalize('NFKC',text).casefold().split())
 return hashlib.sha256(text.encode('utf8')).hexdigest()


def present(value):
 return value is not None and value != {} and value != [] and not (isinstance(value,str) and not value.strip())


def inputs():
 broad=json.loads((BASE/'functional_atoms_v0_10_2/broad_process_inventory_v0_1/summary.json').read_text(encoding='utf8'))
 master=json.loads((ROOT/'data/processed/functional_atoms/v0.10.2/manifest.json').read_text(encoding='utf8'))
 d=ROOT/'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
 v06=json.loads((d/'manifest.json').read_text(encoding='utf8'))
 result=[]
 for split in ('candidate_train','candidate_validation'):
  x=v06['selection'][split]
  result.append({'pool':'historical_v06_'+split,'split':split,'path':str((d/x['file']).relative_to(ROOT)),
                 'sha256':x['sha256'],'expected_rows':x['rows']})
 for x in broad['input_files']:
  result.append({'pool':x['pool'],'split':'unlinked_review_only' if x['pool']=='unlinked_ultrafeedback_review' else 'candidate_train',
                 'path':x['path'],'sha256':x['sha256'],'expected_rows':x['rows_read']})
 for x in master['train_and_validation_components']:
  if x['split']=='candidate_validation':
   result.append({'pool':'master_'+x['version']+'_candidate_validation','split':x['split'],
                  'path':x['path'],'sha256':x['sha256']})
 for pool,directory in [('prosocial_validation','v0.3_dialogue_judgment_review'),
                         ('helpsteer_validation','v0.4_helpsteer_sft_views_review'),
                         ('natural_decision_validation','v0.7_natural_decision_review')]:
  base=ROOT/'data/processed/gradient_process_candidates'/directory
  info=json.loads((base/'manifest.json').read_text(encoding='utf8'))['files']['candidate_validation.jsonl.gz']
  result.append({'pool':pool,'split':'candidate_validation',
                 'path':str((base/'candidate_validation.jsonl.gz').relative_to(ROOT)),'sha256':info['sha256'],
                 **({'expected_rows':info['records']} if 'records' in info else {})})
 return result


def main():
 if OUT.exists(): raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE+3*1024**3: raise RuntimeError('insufficient disk reserve')
 OUT.mkdir(parents=True)
 state={'status':'verifying_sources','rows':0,'started_utc':datetime.now(timezone.utc).isoformat()}
 dump(OUT/'status.json',state)
 start=time.monotonic();db=None
 try:
  sources=inputs()
  for s in sources:
   if sha(ROOT/s['path'])!=s['sha256']: raise ValueError('source hash mismatch: '+s['path'])
  historical={}
  if HIST.is_file():
   for line in HIST.open(encoding='utf8'):
    row=json.loads(line)
    historical[row['sample_id']]={'status':row['direct_ai_review_status'],
                                  'observation_count':len(row['direct_ai_observations']),
                                  'input_sha256':row['input_sha256'], 'target_sha256':row['target_sha256']}
  db=sqlite3.connect(OUT/'exact_overlap_index.sqlite3')
  db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=NORMAL')
  db.execute('PRAGMA temp_store=FILE');db.execute('PRAGMA cache_size=-65536')
  db.execute('CREATE TABLE rows (pool TEXT, line INTEGER, sample_id TEXT, split TEXT, input_hash TEXT)')
  db.execute('CREATE TABLE groups (pool TEXT, line INTEGER, split TEXT, group_key TEXT)')
  counts=Counter(); per_pool={}; pending_rows=[];pending_groups=[];progress=0
  with gzip.open(OUT/'record_index.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
   for src in sources:
    pool=src['pool'];path=ROOT/src['path'];opener=gzip.open if path.suffix=='.gz' else open
    sub=Counter();num=0
    with opener(path,'rt',encoding='utf8') as inp:
     for num,line in enumerate(inp,1):
      row=json.loads(line)
      sid=row.get('sample_id')
      if not isinstance(sid,str): raise ValueError('missing sample id '+pool+':'+str(num))
      source=row.get('source') if isinstance(row.get('source'),dict) else {}
      original_input=row.get('prompt') if 'prompt' in row else row.get('input')
      target=row.get('target') if 'target' in row else row.get('reference')
      unadapted=pool in ('unlinked_ultrafeedback_review','prosocial_source_annotations','prosocial_validation')
      target_kind=('task_or_selected_reference_not_adapted' if unadapted else
                   'missing' if not present(target) else
                   'text' if isinstance(target,str) else 'structured_source_reference')
      group_keys=keys(row)
      ihash=canonical_hash(original_input)
      raw_text=json.dumps([original_input,target],ensure_ascii=False,separators=(',',':'))
      replace_char='\ufffd' in raw_text
      op=row.get('operation') or row.get('operation_candidates')
      link=historical.get(sid)
      input_sha=hashlib.sha256(original_input.encode('utf8')).hexdigest() if isinstance(original_input,str) else None
      target_sha=hashlib.sha256(target.encode('utf8')).hexdigest() if isinstance(target,str) else None
      exact=bool(link and input_sha and target_sha and input_sha==link['input_sha256'] and target_sha==link['target_sha256'])
      review_link={'match_type':('exact_input_target_text_sha256' if exact else 'sample_id_only_unverified' if link else 'none'),
                   'observation_count':link['observation_count'] if link else 0,
                   'note':'Sample-ID-only matches are leads; the input or target differs or is structured.'}
      entry={'pool':pool,'source_path':src['path'],'source_sha256':src['sha256'],'source_line':num,
        'sample_id':sid,'split':src['split'],'operation_as_recorded':op,
        'source_dataset':scalar(source.get('dataset_id') or row.get('source_dataset')),
        'declared_license':scalar(source.get('declared_license') or source.get('license_declared_by_source')),
        'source_language_field':scalar(row.get('source_language_field') or row.get('language_field') or row.get('language')),
        'recorded_group_keys':group_keys,'canonical_input_representation_sha256':ihash,
        'target_kind':target_kind,'contains_unicode_replacement_character':replace_char,
        'historical_direct_review_link':review_link,
        'semantic_status':'not_approved_by_index','rights_status':'not_cleared_by_index',
        'ready_for_training':False}
      out.write(json.dumps(entry,ensure_ascii=False,separators=(',',':'))+'\n')
      pending_rows.append((pool,num,sid,src['split'],ihash))
      pending_groups.extend((pool,num,src['split'],g) for g in group_keys)
      counts['rows']+=1;sub['rows']+=1
      sub['target_kind/'+target_kind]+=1;sub['replacement_character']+=int(replace_char)
      sub['missing_recorded_group_keys']+=int(not group_keys)
      sub['exact_historical_review_content_match']+=int(exact and link['observation_count']>0)
      sub['sample_id_only_historical_review_link']+=int(bool(link) and not exact and link['observation_count']>0)
      if len(pending_rows)>=5000:
       db.executemany('INSERT INTO rows VALUES (?,?,?,?,?)',pending_rows);pending_rows.clear()
       db.executemany('INSERT INTO groups VALUES (?,?,?,?)',pending_groups);pending_groups.clear()
      if time.monotonic()-progress>20:
       if shutil.disk_usage(ROOT).free < RESERVE: raise RuntimeError('disk reserve below 35 GiB')
       state.update(status='scanning',rows=counts['rows'],pool=pool,line=num,elapsed_seconds=round(time.monotonic()-start,1))
       dump(OUT/'status.json',state);print('PROGRESS',json.dumps(state),flush=True);progress=time.monotonic()
    if src.get('expected_rows') is not None and num!=src['expected_rows']:
     raise ValueError('row count mismatch: '+pool)
    per_pool[pool]=dict(sub);db.commit();print('POOL_COMPLETE',pool,num,flush=True)
   if pending_rows:db.executemany('INSERT INTO rows VALUES (?,?,?,?,?)',pending_rows)
   if pending_groups:db.executemany('INSERT INTO groups VALUES (?,?,?,?)',pending_groups)
   db.commit()
  state.update(status='indexing_exact_overlap',rows=counts['rows']);dump(OUT/'status.json',state)
  db.execute('CREATE INDEX rows_input_split ON rows(input_hash,split)')
  db.execute('CREATE INDEX groups_key_split ON groups(group_key,split)')
  db.execute("CREATE TABLE input_cross_split AS SELECT input_hash FROM rows WHERE input_hash IS NOT NULL AND split IN ('candidate_train','candidate_validation') GROUP BY input_hash HAVING COUNT(DISTINCT split)>1")
  db.execute("CREATE TABLE group_cross_split AS SELECT group_key FROM groups WHERE split IN ('candidate_train','candidate_validation') GROUP BY group_key HAVING COUNT(DISTINCT split)>1")
  input_leads=db.execute('SELECT COUNT(*) FROM input_cross_split').fetchone()[0]
  group_leads=db.execute('SELECT COUNT(*) FROM group_cross_split').fetchone()[0]
  db.commit();db.close();db=None
  result={'status':'all_listed_candidate_rows_indexed_semantics_pending',
   'created_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':round(time.monotonic()-start,1),
   'sources':sources,'rows':counts['rows'],'per_pool':per_pool,
   'cross_train_validation_canonical_input_hashes':input_leads,
   'cross_train_validation_recorded_group_keys':group_leads,
   'historical_ai_index_sha256':sha(HIST) if HIST.is_file() else None,
   'record_index_sha256':sha(OUT/'record_index.jsonl.gz'),'script_sha256':sha(Path(__file__)),
   'limitations':['Rows across pools and versions can overlap; this is not a count of unique examples.',
    'Only listed candidate pools are indexed; raw datasets, archived views, protected candidate/test files need separate work.',
    'All row entries are references to preserved source records; no corrected tasks or gold answers are generated.',
    'An exact input representation hash is not semantic deduplication; different formats can prevent matches.',
    'A common group key is an overlap lead, not by itself evidence of contamination.',
    'Historical reviews only count as an exact content match when input and target text hashes both match; ID-only links are leads.',
    'Declared operation, source license and language can be incorrect; no rights clearance or semantic approval is implied.',
    'Protected and final-test references are not read.']}
  dump(OUT/'manifest.json',result);dump(OUT/'status.json',result)
  print('COMPLETE',json.dumps({'rows':counts['rows'],'input_leads':input_leads,'group_leads':group_leads}),flush=True)
 except BaseException as exc:
  if db is not None:db.close()
  state.update(status='failed_or_interrupted',error=str(exc),traceback=traceback.format_exc())
  dump(OUT/'status.json',state);raise


if __name__=='__main__':main()
