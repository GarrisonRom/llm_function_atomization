#!/usr/bin/env python3
"""Extract only input-side snippets for higher-overlap group leads.

No Wiki edit-after text or source-annotation file is opened. Protected input
snippets are sensitive evaluation material; outputs remain in project tmp,
are not reference answers, and cannot by themselves establish duplication.
"""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,unicodedata
ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_2'
REAL=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
WIKI=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
MW=ROOT/'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
MW_SRC=ROOT/'tmp/multiwoz_local_ranges_20261120_v0_2'
DEST=ROOT/'tmp/crosssource_higher_overlap_contexts_20261121_v0_1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def main():
 if DEST.exists():raise FileExistsError(DEST)
 sm=json.loads((SCREEN/'manifest.json').read_text(encoding='utf8'))
 leadfile=SCREEN/'group_pair_overlap_leads.jsonl.gz'
 if sha(leadfile)!=sm['output_sha256']:raise ValueError('lead file checksum mismatch')
 leads=[r for r in read(leadfile) if r['distinct_matching_anchor_count']>=2]
 leads.sort(key=lambda r:(-r['distinct_matching_anchor_count'],r['left_dataset'],r['right_dataset'],r['left_group'],r['right_group']))
 wanted=defaultdict(set)
 for r in leads:
  for e in r['evidence']:
   wanted[r['left_dataset']].add((e['left_sample_id'],e['left_field']))
   wanted[r['right_dataset']].add((e['right_sample_id'],e['right_field']))
 values={}
 for row in read(REAL/'requests_unreviewed.jsonl.gz'):
  sid=row['sample_id'];dataset='ragtruth' if row['adapted_operation_to_review']=='judge' else ('hh' if row['adapted_operation_to_review']=='choose' else 'coedit')
  for wanted_sid,field in wanted[dataset]:
   if sid==wanted_sid:values[(dataset,sid,field)]=norm(row[field])
 for row in read(WIKI/'protected_before_only.jsonl.gz'):
  key=(row['sample_id'],'before')
  if key in wanted['wikiedits']:values[('wikiedits',key[0],key[1])]=norm(row['before'])
 if wanted['multiwoz']:
  byfile=defaultdict(list)
  for row in read(MW/'protected_index.jsonl.gz'):
   if (row['dialogue_id'],'utterances') in wanted['multiwoz']:byfile[row['source_file']].append(row)
  for name,rows in byfile.items():
   data=json.loads((MW_SRC/name).read_text(encoding='utf8'))
   for r in rows:
    d=data[r['source_array_index_0based']]
    if d['dialogue_id']!=r['dialogue_id']:raise ValueError('dialogue position mismatch')
    values[('multiwoz',r['dialogue_id'],'utterances')]=norm(' '.join(str(t.get('utterance','')) for t in d['turns']))
 out=[]
 for r in leads:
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
    'left_context':left[max(0,a-64):min(len(left),a+w+64)],
    'right_context':right[max(0,b-64):min(len(right),b+w+64)]})
  out.append({'left_dataset':r['left_dataset'],'right_dataset':r['right_dataset'],
   'left_group':r['left_group'],'right_group':r['right_group'],
   'distinct_matching_anchor_count':r['distinct_matching_anchor_count'],'evidence':evidence})
 body=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in out)
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'selected_pair_count':len(out),
    'selection':'all group pairs with at least two distinct 32-char matching anchors, rank descending',
    'screen_manifest_sha256':sha(SCREEN/'manifest.json'),'script_sha256':sha(Path(__file__)),
    'snippets_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
    'status':'protected_input_snippets_for_assistant_triage_not_final_reference',
    'limitations':['Only input snippets were extracted; no Wiki after-texts or source annotation files opened.',
     'Snippets can be sensitive and do not establish duplicate tasks by themselves.',
     'Pairs with only one shared anchor were not extracted and remain pending.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'snippets.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'selected_pair_count':len(out)},ensure_ascii=False))
if __name__=='__main__':main()
