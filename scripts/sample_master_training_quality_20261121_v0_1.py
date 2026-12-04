#!/usr/bin/env python3
"""Draw reproducible, stratified random rows from two master training views.

No protected test data are read. Selection is uniform over file rows in each
declared (view, operation) stratum; no length, label-quality, or source filter
is applied. It is not an independent-material or project-wide random sample.
"""
import collections
import hashlib
import json
import random
import secrets
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/data_audits/candidate_review_overlay_20261121_v0_2'
QFILE=ROOT/'outputs/data_audits/known_prompt_overlap_quarantine_20261121_v0_1/quarantine_keys.jsonl'
OUT=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_1'
QUOTA={'master_v0.9.1':{'produce':24,'judge':24,'choose':24,'change':24},
       'master_v0.10.1':{'judge':6,'choose':6,'change':6}}
INDEX_COLUMNS=['pool','source_path','source_sha256','source_line','sample_id',
               'operation_as_recorded_json','recorded_group_keys','existing_cross_split_quarantine']


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def main():
 if OUT.exists():raise FileExistsError(OUT)
 old=json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
 qmanifest=json.loads((QFILE.parent/'manifest.json').read_text(encoding='utf8'))
 if sha(QFILE)!=qmanifest['quarantine_keys_sha256']:raise ValueError('quarantine hash mismatch')
 known_ids={x['sample_id'] for x in map(json.loads,QFILE.read_text(encoding='utf8').splitlines()) if x['key_kind']=='sample_id'}
 # Drawn before examining candidate contents; recorded so the selection can be reproduced.
 seed=secrets.token_hex(32); rng=random.Random(int(seed,16))
 reservoir={};seen=collections.Counter()
 for pool,operations in QUOTA.items():
  idx=OLD/(pool+'.parquet');metadata=old['outputs'][idx.name]
  if sha(idx)!=metadata['sha256']:raise ValueError('index digest mismatch: '+pool)
  table=pq.ParquetFile(idx)
  for batch in table.iter_batches(batch_size=65536,columns=INDEX_COLUMNS):
   for row in batch.to_pylist():
    if row['pool']!=pool:raise ValueError('unexpected pool value')
    op=json.loads(row['operation_as_recorded_json'])
    if op not in operations:continue
    key=(pool,op);seen[key]+=1;n=seen[key];k=operations[op]
    row['known_prompt_overlap_id_match']=row['sample_id'] in known_ids
    box=reservoir.setdefault(key,[])
    if n<=k:box.append(row)
    else:
     j=rng.randrange(n)
     if j<k:box[j]=row
  if sum(n for (p,_),n in seen.items() if p==pool)!=metadata['rows']:
   raise ValueError('unhandled or missing index rows in '+pool)
 for pool,ops in QUOTA.items():
  for op,k in ops.items():
   if len(reservoir.get((pool,op),[]))!=k:raise ValueError('insufficient stratum rows')
 selected=[r for key in sorted(reservoir) for r in reservoir[key]]
 selected.sort(key=lambda r:(r['pool'],r['source_line']))
 by_path=collections.defaultdict(dict)
 for r in selected:
  line=r['source_line'];path=r['source_path']
  if line in by_path[path]:raise ValueError('duplicate selected position')
  by_path[path][line]=r
 # Check source bytes match the indexed snapshots, then fetch complete selected rows.
 for relative,positions in by_path.items():
  p=ROOT/relative
  hashes={r['source_sha256'] for r in positions.values()}
  if len(hashes)!=1 or sha(p)!=next(iter(hashes)):raise ValueError('candidate snapshot mismatch: '+relative)
  with p.open(encoding='utf8') as f:
   for line_no,line in enumerate(f,1):
    if line_no not in positions:continue
    r=positions[line_no];record=json.loads(line)
    if record.get('sample_id')!=r['sample_id'] or record.get('operation')!=json.loads(r['operation_as_recorded_json']):
     raise ValueError('index-to-record identity mismatch')
    r['record']=record
  if any('record' not in r for r in positions.values()):raise ValueError('selected source row missing')
 group_to_items=collections.defaultdict(list)
 for i,r in enumerate(selected,1):
  r['review_item']=i
  for g in r['recorded_group_keys'] or []:group_to_items[g].append(i)
 shared={g:ids for g,ids in group_to_items.items() if len(ids)>1}
 OUT.mkdir(parents=True)
 out=OUT/'sampled_records.jsonl'
 out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf8')
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'random_selection_not_yet_reviewed',
  'population':'two listed master candidate_train file views only, all rows by declared operation',
  'seed_hex':seed,'random_generator':'Python random.Random; reservoir Algorithm R',
  'population_file_records_by_stratum':{p+'/'+o:n for (p,o),n in sorted(seen.items())},
  'selected_by_stratum':{p+'/'+o:len(v) for (p,o),v in sorted(reservoir.items())},
  'sample_count':len(selected),'shared_recorded_group_keys_in_sample':shared,
  'sampled_sha256':sha(out),'index_manifest_sha256':sha(OLD/'manifest.json'),
  'source_file_sha256':{p:next(iter({r['source_sha256'] for r in v.values()})) for p,v in by_path.items()},
  'script_sha256':sha(Path(__file__)),
  'limits':['Sampling unit is a file row; versions and material groups can overlap.',
    'Equal per-operation quotas are disproportional; do not average across strata as population rates.',
    'No length, source, license, or task-quality filter; all selected rows need review, including unwieldy ones.',
    'Candidate labels, licenses, groups, quality and split are not verified by this selection.',
    'This training-side audit does not read protected test references and cannot verify independent test readiness.',
    'Known quarantine IDs are flagged but additional quarantine rules still apply.',
    'No row is automatically approved and no training data are changed.']}
 (OUT/'selection_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'sample_count':len(selected),'selected_by_stratum':manifest['selected_by_stratum'],
                   'sampled_sha256':manifest['sampled_sha256'],'shared_groups':len(shared)},ensure_ascii=False))


if __name__=='__main__':main()
