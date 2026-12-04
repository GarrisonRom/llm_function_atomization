#!/usr/bin/env python3
"""Select further existing calibration records without inspecting protected content.

The selection is deterministic by source-group and recorded hash, not based on
automatic quality scores. Wiki records in non-English languages are provided
for competent reviewers; extraction alone is not a semantic judgment.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import shutil

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
REAL=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
IDX=ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1/calibration_empty_index.jsonl.gz'
OLD1=ROOT/'tmp/semantic_calibration_material_20261120.json'
OLD2=ROOT/'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json'
WIKI=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
WOLD=ROOT/'tmp/wikiedits_calibration_material_20261120.json'
MWZ=ROOT/'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
SEED='calibration-expansion-20261121-v1'


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def read_gz(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def rank(value):return hashlib.sha256((SEED+'|'+value).encode()).hexdigest()
def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists')
 if shutil.disk_usage(ROOT).free<35*1024**3:raise RuntimeError('disk reserve unavailable')
 old1=json.loads(OLD1.read_text(encoding='utf8'));old2=json.loads(OLD2.read_text(encoding='utf8'))
 seen={x['sample_id'] for x in old1['real_process_calibration']+old2['real_process_calibration']}
 # At most one new response per already-calibrated RAGTruth source group.
 index=list(read_gz(IDX)); candidates=[r for r in index if r['candidate_operation']=='judge' and r['sample_id'] not in seen]
 selected={}
 for row in sorted(candidates,key=lambda r:(rank(r['sample_id']),r['sample_id'])):
  selected.setdefault(row['source_group_sha256'],row['sample_id'])
 if len(selected)!=25:raise ValueError('expected 25 calibration judge groups')
 wanted=set(selected.values()); found={}
 for row in read_gz(REAL/'requests_unreviewed.jsonl.gz'):
  if row['sample_id'] in wanted:found[row['sample_id']]=row
 if set(found)!=wanted:raise ValueError('missing selected judge records')
 judge=[found[selected[g]] for g in sorted(selected)]
 # New Wiki page groups selected in the calibration subset, disjoint from the
 # previously reviewed pages. Selection does not inspect before/after text.
 old_w=json.loads(WOLD.read_text(encoding='utf8'))
 old_pages={r['metadata']['page_group'] for r in old_w['records']}
 candidates=[]
 wiki_path=WIKI/'calibration_source_pairs_unreviewed.jsonl.gz'
 wmanifest=json.loads((WIKI/'manifest.json').read_text(encoding='utf8'))
 if sha(wiki_path)!=wmanifest['files'][wiki_path.name]:raise ValueError('wiki checksum mismatch')
 for row in read_gz(wiki_path):
  if row['page_group'] not in old_pages:
   candidates.append(row)
 selected_wiki=[]
 for lang,quota in {'english':20,'german':5,'italian':5,'ukrainian':5}.items():
  groups=set()
  for row in sorted((r for r in candidates if r['language_as_declared']==lang),key=lambda r:(rank(r['sample_id']),r['sample_id'])):
   if row['page_group'] in groups:continue
   selected_wiki.append(row);groups.add(row['page_group'])
   if len(groups)==quota:break
  if len(groups)!=quota:raise ValueError('insufficient wiki groups '+lang)
 mpath=MWZ/'calibration_source_dialogues.jsonl.gz'
 mm=json.loads((MWZ/'manifest.json').read_text(encoding='utf8'))
 if sha(mpath)!=mm['files_sha256'][mpath.name]:raise ValueError('dialogue checksum mismatch')
 dialogues=list(read_gz(mpath));used={'PMUL1739.json','SNG01534.json','MUL0116.json','MUL0814.json'}
 # The first ten were previously displayed; select the next 25 in pre-recorded order.
 chosen=[r for r in dialogues[10:] if r['source_index']['dialogue_id'] not in used][:25]
 if len(chosen)!=25:raise ValueError('insufficient dialogue calibration')
 payload={'status':'calibration_source_material_only_not_reviewed',
          'selection':'one additional answer per preexisting RAGTruth calibration group by SHA256 rank; Wiki distinct pages outside prior review, fixed rank; MultiWOZ calibration order positions after first ten',
          'seed':SEED,'judge_existing_group_responses':judge,'wiki_source_pairs':selected_wiki,
          'multiwoz_calibration_dialogues':chosen,
          'warnings':['25 Judge answers share 25 source groups previously observed; not independent source groups.',
                      'No Wiki edit instruction supplied by source; after version is unverified.',
                      'Non-English material needs qualified language review.',
                      'Protected source records and references are not selected for this extraction.']}
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 out=STAGE/'source_subset.json'
 with out.open('x',encoding='utf8') as f:json.dump(payload,f,ensure_ascii=False,indent=2);f.write('\n')
 result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':payload['status'],
         'counts':{'judge_responses':len(judge),'multiwoz_dialogues':len(chosen),'wiki_pairs':len(selected_wiki)},
         'wiki_by_language':dict(Counter(r['language_as_declared'] for r in selected_wiki)),
         'script_sha256':sha(Path(__file__)),'output_sha256':sha(out),
         'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (IDX,REAL/'requests_unreviewed.jsonl.gz',OLD1,OLD2,wiki_path,WOLD,mpath)},
         'independent_human_reviewers_completed':0}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'counts':result['counts'],'wiki_by_language':result['wiki_by_language']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
