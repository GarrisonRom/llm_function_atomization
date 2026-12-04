#!/usr/bin/env python3
"""Reserve 24 new source groups for AI quality review, never final testing.

The selection is deterministic and based only on pre-existing indices. A
group-level exclusion overlay is written before any selected answer or edit
after-text is opened, so exposure is tracked even if the extraction fails.
Existing quarantine overlays remain in force. This is a small pilot, not an
estimate of corpus quality or a frozen evaluation set.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
RINDEX=ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1/protected_reviewer_a_empty_index.jsonl.gz'
WINDEX=ROOT/'outputs/data_audits/wikiedits_screened_review_20261121_v0_1/reviewer_a_empty_index.jsonl.gz'
SHORT=ROOT/'outputs/data_audits/short_crosssource_overlap_triage_20261121_v0_1/triage_ids.jsonl'
LONG=ROOT/'outputs/data_audits/crosssource_overlap_quarantine_20261121_v0_1/quarantined_ids.jsonl'
RREQ=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine/requests_unreviewed.jsonl.gz'
WBEFORE=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine/protected_before_only.jsonl.gz'
WAFTER=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine/protected_after_unverified.jsonl.gz'
CONTRACT=ROOT/'docs/research/functional_scoring_contract_working_v0_2_20261121.md'
DEST=ROOT/'outputs/data_audits/additional_ai_review_pilot_20261121_v0_1'
SEED='additional-ai-review-pilot-20261121-v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(op,gid):return hashlib.sha256((SEED+'|'+op+'|'+gid).encode('utf8')).hexdigest()
def rgz(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def jsonlines(path):
 for line in path.read_text(encoding='utf8').splitlines():
  if line.strip():yield json.loads(line)
def main():
 if DEST.exists():raise FileExistsError(DEST)
 if not CONTRACT.is_file():raise FileNotFoundError(CONTRACT)
 expected={
  RINDEX: json.loads((RINDEX.parent/'manifest.json').read_text(encoding='utf8'))['files'][RINDEX.name],
  WINDEX: json.loads((WINDEX.parent/'manifest.json').read_text(encoding='utf8'))['files_sha256'][WINDEX.name],
  SHORT: json.loads((SHORT.parent/'manifest.json').read_text(encoding='utf8'))['overlay_sha256'],
  LONG: json.loads((LONG.parent/'manifest.json').read_text(encoding='utf8'))['overlay_sha256'],
 }
 for path,digest in expected.items():
  if sha(path)!=digest:raise ValueError('index or overlay checksum mismatch: '+str(path))
 block=set()
 for row in jsonlines(SHORT):block.add((row['dataset'],row['source_group']))
 for row in jsonlines(LONG):block.add((row['dataset'],row['source_group_sha256']))
 ri=list(rgz(RINDEX));wi=list(rgz(WINDEX))
 chosen=[]
 for op,dataset in [('judge','ragtruth'),('choose','hh')]:
  groups={r['source_group_sha256'] for r in ri if r['candidate_operation']==op
          and (dataset,r['source_group_sha256']) not in block}
  if len(groups)<8:raise ValueError('not enough unflagged groups: '+op)
  picked=sorted(groups,key=lambda g:(rank(op,g),g))[:8]
  for group in picked:
   group_rows=[r for r in ri if r['candidate_operation']==op and r['source_group_sha256']==group]
   row=min(group_rows,key=lambda r:(rank(op+'-sample',r['sample_id']),r['sample_id']))
   chosen.append({'dataset':dataset,'operation':op,'group':group,'sample_id':row['sample_id']})
 for lang,n in [('english',4),('german',2),('italian',2)]:
  groups={r['page_group'] for r in wi if r['language_as_declared']==lang
          and ('wikiedits',r['page_group']) not in block}
  picked=sorted(groups,key=lambda g:(rank('wiki-'+lang,g),g))[:n]
  if len(picked)!=n:raise ValueError('not enough groups: '+lang)
  for group in picked:
   group_rows=[r for r in wi if r['language_as_declared']==lang and r['page_group']==group]
   row=min(group_rows,key=lambda r:(rank('wiki-sample',r['sample_id']),r['sample_id']))
   chosen.append({'dataset':'wikiedits','operation':'change_source_pair','language':lang,
                  'group':group,'sample_id':row['sample_id']})
 if len({(x['dataset'],x['group']) for x in chosen})!=24:raise ValueError('duplicate selected groups')
 if any((x['dataset'],x['group']) in block for x in chosen):raise ValueError('blocked group selected')
 # Record exposure first; if extraction fails, the exclusion still applies.
 DEST.mkdir(parents=True,exist_ok=False,mode=0o700)
 overlay=[{'dataset':x['dataset'],'source_group':x['group'],'selected_sample_id':x['sample_id'],
   'reason':'reserved_for_assistant_calibration_and_reference_exposure',
   'disposition':'exclude_entire_group_from_final_independent_test'} for x in chosen]
 (DEST/'excluded_groups.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in overlay),encoding='utf8',newline='\n')
 selection={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'reserved_groups_excluded_from_final_before_reference_access',
   'seed':SEED,'counts':dict(Counter(x['operation'] for x in chosen)),
   'chosen':chosen,'contract_working_draft_sha256':sha(CONTRACT),
   'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [RINDEX,WINDEX,SHORT,LONG]},
   'overlay_sha256':sha(DEST/'excluded_groups.jsonl'),
   'limitations':['Indices exclude known hits only; no claim of full history, translation, semantic or pretraining independence.',
    'Only 24 deliberately allocated groups, not a representative dataset evaluation.',
    'Wiki edit pairs do not include an original editing instruction.',
    'All selected groups are permanently excluded from this project final independent test.']}
 (DEST/'selection_manifest.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 selected={x['sample_id']:x for x in chosen}
 real={r['sample_id']:r for r in rgz(RREQ) if r['sample_id'] in selected}
 before={r['sample_id']:r for r in rgz(WBEFORE) if r['sample_id'] in selected}
 after={r['sample_id']:r for r in rgz(WAFTER) if r['sample_id'] in selected}
 result=[]
 for x in chosen:
  sid=x['sample_id']
  if x['dataset']=='wikiedits':
   if sid not in before or sid not in after:raise ValueError('missing Wiki row: '+sid)
   result.append({'selection':x,'source_before':before[sid],'source_after_unverified':after[sid],
    'scope':'source revision pair with no original instruction; excluded from final test'})
  else:
   if sid not in real:raise ValueError('missing real-process row: '+sid)
   result.append({'selection':x,'source_record':real[sid],
    'scope':'previously protected source request/candidate; exposed for calibration and excluded from final test'})
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in result)
 (DEST/'source_subset.jsonl').write_text(body,encoding='utf8',newline='\n')
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'source_extracted_for_single_assistant_pilot_review',
    'selection_manifest_sha256':sha(DEST/'selection_manifest.json'),
    'script_sha256':sha(Path(__file__)),'source_subset_sha256':sha(DEST/'source_subset.jsonl'),
    'source_data_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [RREQ,WBEFORE,WAFTER]},
    'records':len(result),'reviewed':0,
    'warning':'Contains protected source records and unverified Wiki after-text; selected groups have a permanent new test exclusion overlay.'}
 (DEST/'extraction_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'selected':len(result),'counts':selection['counts'],'exclusion':'recorded_before_extraction'}))
if __name__=='__main__':main()
