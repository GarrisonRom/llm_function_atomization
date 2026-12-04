#!/usr/bin/env python3
"""Find ANLI entailment labels whose source reasons contain uncertainty cues.

This is a lexical review queue only; it does not infer contradictions or fix
labels. Only the specified candidate train and validation files are read.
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
OUT=ROOT/'outputs/data_audits/anli_rationale_leads_20261121_v0_1'
POOLS=('master_v0.9.1','master_v0.9.1_candidate_validation',
       'master_v0.10.1','master_v0.10.1_candidate_validation')
PATTERNS={
 'nothing_about':r'\bnothing (?:about|in the (?:text|passage|premise|snippet))\b',
 'no_evidence':r'\bno (?:evidence|information|indication|mention|reason to (?:infer|conclude))\b',
 'not_stated':r"\b(?:not|never|isn't|wasn't|doesn't|didn't)\s+(?:explicitly\s+)?(?:mention(?:ed)?|stat(?:e|ed)|specif(?:y|ied)|indicat(?:e|ed)|imply|say|says|known|clear)\b",
 'cannot_infer':r"\b(?:cannot|can't|could not|couldn't|unable to)\s+(?:infer|determine|tell|conclude|know|say)\b",
 'uncertain_word':r'\b(?:insufficient information|not enough information|unknown|not necessarily)\b',
}
REGEX={k:re.compile(v) for k,v in PATTERNS.items()}


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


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
     scanned+=1;row=json.loads(line);fn=row.get('function_id')
     if fn not in ('adversarial_nli_relation','itemized_response_check_anli'):continue
     c=stats[(pool,fn)];c['records']+=1;ref=row.get('reference') or {}
     if fn=='adversarial_nli_relation':
      items=[{'item_id':None,'source_sample_id':row.get('sample_id'),'label':ref.get('label'),
              'reason':ref.get('annotator_reason')}]
     else:
      items=[{'item_id':x.get('item_id'),'source_sample_id':x.get('source_sample_id'),
              'label':x.get('label'),'reason':x.get('source_annotator_reason')}
             for x in ref.get('items',[]) if isinstance(x,dict)]
     c['items']+=len(items);record_flag=False
     for item in items:
      if item['label']!='entailment':continue
      c['entailment_items']+=1;reason=item['reason']
      if not isinstance(reason,str) or not reason.strip():c['entailment_reason_missing']+=1;continue
      c['entailment_reason_available']+=1
      text=unicodedata.normalize('NFKC',reason).casefold();matched=[]
      for name,pattern in REGEX.items():
       m=pattern.search(text)
       if m:matched.append({'kind':name,'matched_text':m.group(0)})
      if matched:
       record_flag=True;c['entailment_items_with_cue']+=1
       out.write(json.dumps({'pool':pool,'source_path':src['path'],'source_line':lineno,
        'sample_id':row.get('sample_id'),'function_id':fn,'item_id':item['item_id'],
        'source_sample_id':item['source_sample_id'],'label_as_recorded':item['label'],
        'matched_cues':matched},ensure_ascii=False)+'\n')
     if record_flag:c['records_with_at_least_one_cue']+=1
   if scanned!=idx['per_pool'][pool]['rows']:raise ValueError('source row count mismatch '+pool)
   print('POOL_COMPLETE',pool,'rows',scanned,flush=True)
 result={'status':'anli_rationale_lexical_leads_complete_not_semantic_review',
  'created_utc':datetime.now(timezone.utc).isoformat(),'sources':[sources[x] for x in POOLS],
  'counts':[{'pool':p,'function_id':fn,**dict(c)} for (p,fn),c in sorted(stats.items())],
  'cue_patterns':PATTERNS,'normalization':'Unicode NFKC then casefold',
  'leads_sha256':sha(OUT/'leads.jsonl.gz'),'index_manifest_sha256':sha(INDEX),
  'script_sha256':sha(Path(__file__)),
  'limitations':['Cue occurrence is not evidence that the label is wrong; reasons can be qualified or discuss other claims.',
   'Absence of a cue does not mean the label or reason is correct.',
   'The source reason may describe an annotator or model difficulty rather than a complete justification.',
   'Grouped records and source records can overlap and their counts must not be summed as distinct cases.',
   'Only named train and validation candidate files were checked; no protected final-test file was opened.',
   'No label was changed and no item was accepted or rejected for training.']}
 (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('COMPLETE',json.dumps({'groups':len(result['counts']),'leads_sha256':result['leads_sha256']}),flush=True)


if __name__=='__main__':main()
