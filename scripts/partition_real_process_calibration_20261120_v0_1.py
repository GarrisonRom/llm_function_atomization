#!/usr/bin/env python3
"""Reserve calibration groups before inspecting candidates; leave the rest protected."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,io,json,shutil
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SRC=ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
BLIND=ROOT/'outputs/data_audits/real_process_blind_review_20261120_v0_1'
DEST=ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:
   if l.strip():yield json.loads(l)
def out(p,rows):
 with p.open('xb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
   with io.TextIOWrapper(z,encoding='utf8',newline='\n') as w:
    for r in rows:w.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def rank(seed,s):return hashlib.sha256((seed+'|'+s).encode('utf8')).hexdigest()
def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination exists')
 if shutil.disk_usage(ROOT).free<36*1024**3:raise RuntimeError('disk reserve unavailable')
 bm=json.loads((BLIND/'manifest.json').read_text(encoding='utf8'))
 path=BLIND/'reviewer_a_empty_index.jsonl.gz'
 if sha(path)!=bm['files'][path.name]:raise ValueError('queue checksum mismatch')
 rows=list(read(path))
 if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('duplicate ID')
 selected=set();coverage={}
 for op in ('judge','choose'):
  groups={r['source_group_sha256'] for r in rows if r['candidate_operation']==op}
  if len(groups)<25:raise ValueError('too few groups for calibration')
  chosen=sorted(groups,key=lambda g:(rank('calibration-v1-'+op,g),g))[:25]
  selected.update(chosen);coverage[op]=len(chosen)
 calibration=[r for r in rows if r['source_group_sha256'] in selected]
 protected=[r for r in rows if r['source_group_sha256'] not in selected]
 if {r['source_group_sha256'] for r in calibration}&{r['source_group_sha256'] for r in protected}:
  raise ValueError('group leakage')
 STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
 out(STAGE/'calibration_empty_index.jsonl.gz',
     sorted(calibration,key=lambda r:(rank('calibration-order-v1',r['sample_id']),r['sample_id'])))
 for name in ('a','b'):
  out(STAGE/f'protected_reviewer_{name}_empty_index.jsonl.gz',
      sorted(protected,key=lambda r:(rank('protected-review-'+name+'-v1',r['sample_id']),r['sample_id'])))
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'partitioned_not_reviewed_not_frozen',
    'script_sha256':sha(Path(__file__)),'input_manifest_sha256':sha(BLIND/'manifest.json'),
    'calibration_selected_groups_by_operation':coverage,
    'calibration_records_by_operation':dict(Counter(r['candidate_operation'] for r in calibration)),
    'protected_records_by_operation':dict(Counter(r['candidate_operation'] for r in protected)),
    'protected_unique_groups_by_operation':{op:len({r['source_group_sha256'] for r in protected if r['candidate_operation']==op})
     for op in ('judge','choose','change')},
    'reviewers_completed':0,
    'warnings':['Calibration groups must not be used as protected test cases.',
       'Candidate materials remain unverified; protected means procedural separation, not quality acceptance.',
       'Old blind-review v0.1 indices include calibration and are superseded for protected review.']}
 m['files']={p.name:sha(p) for p in STAGE.glob('*.gz')}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print('DONE',json.dumps({'calibration':m['calibration_records_by_operation'],'protected':m['protected_records_by_operation']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
