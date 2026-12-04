#!/usr/bin/env python3
"""Create a non-destructive quarantine overlay for exact overlap leads."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_1'
RP=ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1'
DEST=ROOT/'outputs/data_audits/crosssource_overlap_quarantine_20261121_v0_1'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read_gz(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def main():
 if DEST.exists():raise FileExistsError(DEST)
 sm=json.loads((SCREEN/'manifest.json').read_text(encoding='utf8'))
 if sha(SCREEN/'group_pair_overlap_leads.jsonl.gz')!=sm['output_sha256']:
  raise ValueError('screen output checksum mismatch')
 rp=json.loads((RP/'manifest.json').read_text(encoding='utf8'))
 idx=RP/'protected_reviewer_a_empty_index.jsonl.gz'
 if sha(idx)!=rp['files'][idx.name]:raise ValueError('protected index checksum mismatch')
 groups=defaultdict(set)
 for row in read_gz(SCREEN/'group_pair_overlap_leads.jsonl.gz'):
  groups[row['left_dataset']].add(row['left_group'])
  groups[row['right_dataset']].add(row['right_group'])
 # Refuse to leave a new kind of match silently unquarantined. Extend the
 # overlay explicitly if a future screen reports WikiEdits or MultiWOZ hits.
 if set(groups)-{'ragtruth','hh','coedit'}:
  raise ValueError('unimplemented dataset in lead overlay')
 operations={'judge':'ragtruth','choose':'hh','change':'coedit'}
 records=[];found=defaultdict(set)
 for row in read_gz(idx):
  dataset=operations[row['candidate_operation']]
  if row['source_group_sha256'] in groups[dataset]:
   records.append({'sample_id':row['sample_id'],'dataset':dataset,
                   'source_group_sha256':row['source_group_sha256'],
                   'reason':'cross_dataset_literal_overlap_lead',
                   'status':'quarantine_pending_review_not_confirmed_duplicate'})
   found[dataset].add(row['source_group_sha256'])
 if dict(found)!={k:v for k,v in groups.items() if v}:
  raise ValueError('not every matched source group found in protected index')
 records.sort(key=lambda x:(x['dataset'],x['source_group_sha256'],x['sample_id']))
 body=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in records)
 m={'created_utc':datetime.now(timezone.utc).isoformat(),
    'status':'non_destructive_quarantine_overlay_not_a_final_partition',
    'source_screen_manifest_sha256':sha(SCREEN/'manifest.json'),
    'protected_index_sha256':sha(idx),'script_sha256':sha(Path(__file__)),
    'source_groups':{k:len(v) for k,v in groups.items()},
    'records_by_dataset':dict(Counter(x['dataset'] for x in records)),
    'overlay_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
    'limitations':['A match is not proof of duplicate or leakage.',
                   'Overlay must be explicitly consumed by future selection; original index is not changed.',
                   'All prior quarantine rules remain in effect.',
                   'No match elsewhere does not establish independence.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'quarantined_ids.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'source_groups':m['source_groups'],'records_by_dataset':m['records_by_dataset']},ensure_ascii=False))
if __name__=='__main__':main()
