#!/usr/bin/env python3
"""Extract protected-input snippets for the 151 remaining 32-character leads.

The joined real-process input file contains other fields, including answers;
the program parses records but selects and emits only designated input fields.
Wiki after-texts and source-annotation files are not opened. Output is a
restricted working artifact, not an accepted test set or evidence of leakage.
"""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_2'
REAL=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
WIKI=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
MW=ROOT/'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
MW_SRC=ROOT/'tmp/multiwoz_local_ranges_20261120_v0_2'
DEST=ROOT/'tmp/crosssource_single_anchor_contexts_20261121_v0_1'

def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()
def read_gz(path):
 with gzip.open(path,'rt',encoding='utf8') as handle:
  for line in handle:
   if line.strip():yield json.loads(line)
def norm(value):return ' '.join(unicodedata.normalize('NFKC',value).casefold().split())

def main():
 if DEST.exists():raise FileExistsError(DEST)
 sm=json.loads((SCREEN/'manifest.json').read_text(encoding='utf8'))
 leadfile=SCREEN/'group_pair_overlap_leads.jsonl.gz'
 if sha(leadfile)!=sm['output_sha256']:raise ValueError('screen output mismatch')
 for rel,expected in sm['inputs_sha256'].items():
  path=ROOT/rel
  if not path.is_file() or sha(path)!=expected:raise ValueError('input changed: '+rel)
 leads=[r for r in read_gz(leadfile) if r['distinct_matching_anchor_count']==1]
 leads.sort(key=lambda r:(r['left_dataset'],r['right_dataset'],r['left_group'],r['right_group']))
 if len(leads)!=151:raise ValueError('unexpected remaining lead count')
 wanted=defaultdict(set)
 for r in leads:
  for e in r['evidence']:
   wanted[r['left_dataset']].add((e['left_sample_id'],e['left_field']))
   wanted[r['right_dataset']].add((e['right_sample_id'],e['right_field']))
 requested_by_id=defaultdict(list)
 for dataset,items in wanted.items():
  for sid,field in items:requested_by_id[(dataset,sid)].append(field)
 values={}
 for row in read_gz(REAL/'requests_unreviewed.jsonl.gz'):
  dataset={'judge':'ragtruth','choose':'hh','change':'coedit'}.get(row['adapted_operation_to_review'])
  for field in requested_by_id.get((dataset,row['sample_id']),()):
   values[(dataset,row['sample_id'],field)]=norm(row[field])
 for row in read_gz(WIKI/'protected_before_only.jsonl.gz'):
  sid=row['sample_id']
  if ('wikiedits',sid) in requested_by_id:
   values[('wikiedits',sid,'before')]=norm(row['before'])
 byfile=defaultdict(list)
 for row in read_gz(MW/'protected_index.jsonl.gz'):
  if ('multiwoz',row['dialogue_id']) in requested_by_id:byfile[row['source_file']].append(row)
 for filename,rows in byfile.items():
  data=json.loads((MW_SRC/filename).read_text(encoding='utf8'))
  for r in rows:
   dialogue=data[r['source_array_index_0based']]
   if dialogue['dialogue_id']!=r['dialogue_id']:raise ValueError('dialogue index mismatch')
   values[('multiwoz',r['dialogue_id'],'utterances')]=norm(' '.join(str(t.get('utterance','')) for t in dialogue['turns']))
 out=[]
 for index,r in enumerate(leads):
  evidence=[]
  for e in r['evidence']:
   left=values[(r['left_dataset'],e['left_sample_id'],e['left_field'])]
   right=values[(r['right_dataset'],e['right_sample_id'],e['right_field'])]
   a=e['left_normalized_start'];b=e['right_normalized_start'];w=e['normalized_character_length']
   anchor=left[a:a+w]
   if anchor!=right[b:b+w] or hashlib.sha256(anchor.encode('utf8')).hexdigest()!=e['anchor_sha256']:
    raise ValueError('anchor consistency mismatch')
   evidence.append({'left_sample_id':e['left_sample_id'],'right_sample_id':e['right_sample_id'],
    'anchor':anchor,'anchor_sha256':e['anchor_sha256'],
    'left_context':left[max(0,a-96):min(len(left),a+w+96)],
    'right_context':right[max(0,b-96):min(len(right),b+w+96)]})
  out.append({'review_index_0based':index,'left_dataset':r['left_dataset'],'right_dataset':r['right_dataset'],
   'left_group':r['left_group'],'right_group':r['right_group'],'evidence':evidence})
 body=''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in out)
 meta={'created_utc':datetime.now(timezone.utc).isoformat(),
  'selection':'all group pairs with exactly one matching 32-character anchor',
  'pair_count':len(out),'screen_manifest_sha256':sha(SCREEN/'manifest.json'),
  'script_sha256':sha(Path(__file__)),'snippets_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
  'status':'protected_input_snippets_for_ai_triage_not_reference_or_final_test',
  'limitations':['Real-process combined records parsed; only requested input fields selected and emitted.',
   'Wiki after-texts and source annotation files were not opened.',
   'Input contexts are now exposed to the assistant and remain quarantined.',
   'A 32-character shared phrase alone cannot establish duplicate tasks.',
   'No historical training comparison or decision to release quarantine is performed.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'snippets.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'pair_count':len(out),'status':meta['status']}))
if __name__=='__main__':main()
