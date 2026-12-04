#!/usr/bin/env python3
"""Flag possible number or negation changes in CoEdIT candidate records.

These simple string differences are review leads only. They are not semantic
verdicts; authorized edits may legitimately change or rephrase these tokens.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import shutil
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'outputs/data_audits/full_candidate_row_index_20261121_v0_2/manifest.json'
OUT=ROOT/'outputs/data_audits/coedit_preservation_leads_20261121_v0_1'
POOLS=('master_v0.9.1','master_v0.9.1_candidate_validation')
NUMBER=re.compile(r'(?<!\w)\d+(?:[.,]\d+)*(?:%|％)?(?!\w)')
NEGATION=re.compile(r"\b(?:no|not|never|none|neither|nor|cannot|without)\b|n['’]t\b",re.I)


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def norm(text):
 return unicodedata.normalize('NFKC',text).casefold()


def differences(a,b,pattern):
 left=Counter(pattern.findall(norm(a)));right=Counter(pattern.findall(norm(b)))
 return {'source_only':dict(left-right),'target_only':dict(right-left)}


def write_json(path,obj):
 temp=path.with_name(path.name+'.tmp')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(temp,path)


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free<35*1024**3:raise RuntimeError('less than 35 GiB free')
 idx=json.loads(INDEX.read_text(encoding='utf8'));sources={x['pool']:x for x in idx['sources'] if x['pool'] in POOLS}
 if set(sources)!=set(POOLS):raise ValueError('missing expected source')
 OUT.mkdir(parents=True);stats=defaultdict(Counter)
 with gzip.open(OUT/'leads.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
  for pool in POOLS:
   src=sources[pool];p=ROOT/src['path']
   if sha(p)!=src['sha256']:raise ValueError('source checksum mismatch '+pool)
   scanned=0
   with p.open(encoding='utf8') as f:
    for lineno,line in enumerate(f,1):
     scanned+=1;row=json.loads(line);source=row.get('source') or {}
     if source.get('dataset_id')!='coedit':continue
     function=row.get('function_id') or 'missing';c=stats[(pool,function)];c['coedit_rows']+=1
     inp=row.get('input') or {};ref=row.get('reference') or {}
     raw=inp.get('instruction_and_text');target=ref.get('edited_text')
     if not isinstance(raw,str) or ': ' not in raw or not isinstance(target,str) or not target.strip():
      c['not_applicable_unparsed_or_empty']+=1;continue
     original=raw.split(': ',1)[1]
     if not original.strip():c['not_applicable_unparsed_or_empty']+=1;continue
     c['applicable']+=1
     nd=differences(original,target,NUMBER);neg=differences(original,target,NEGATION);flags=[]
     if nd['source_only'] or nd['target_only']:flags.append('number_token_multiset_differs');c['number_token_multiset_differs']+=1
     if neg['source_only'] or neg['target_only']:flags.append('negation_marker_multiset_differs');c['negation_marker_multiset_differs']+=1
     if flags:
      c['rows_with_any_lead']+=1
      out.write(json.dumps({'pool':pool,'source_path':src['path'],'source_line':lineno,
       'sample_id':row.get('sample_id'),'function_id':function,'lead_kinds':flags,
       'number_token_difference':nd,'negation_marker_difference':neg},ensure_ascii=False)+'\n')
   if scanned!=idx['per_pool'][pool]['rows']:raise ValueError('source row count mismatch '+pool)
   print('POOL_COMPLETE',pool,'rows',scanned,flush=True)
 result={'status':'coedit_string_difference_leads_complete_not_semantic_review',
  'created_utc':datetime.now(timezone.utc).isoformat(),'sources':[sources[x] for x in POOLS],
  'counts':[{'pool':p,'function_id':fn,**dict(c)} for (p,fn),c in sorted(stats.items())],
  'number_regex':NUMBER.pattern,'negation_regex':NEGATION.pattern,
  'normalization':'Unicode NFKC then casefold; compare multisets',
  'input_extraction':'substring after first literal colon plus space',
  'leads_sha256':sha(OUT/'leads.jsonl.gz'),'index_manifest_sha256':sha(INDEX),
  'script_sha256':sha(Path(__file__)),
  'limitations':['String differences do not establish errors, omission, semantic contradiction or correctness.',
   'Numbers can be paraphrased, reformatted, inserted or deleted by a legitimate instruction.',
   'Negation can be expressed with other words, and marker changes can be semantically equivalent.',
   'The first-colon source extraction can fail or capture the wrong span.',
   'Only CoEdIT from the two candidate files was checked; no test or protected file was opened.',
   'Records with no lead are unreviewed; no item was edited, removed or accepted for training.']}
 write_json(OUT/'manifest.json',result)
 print('COMPLETE',json.dumps({'groups':len(result['counts']),'leads_sha256':result['leads_sha256']}),flush=True)


if __name__=='__main__':main()
