#!/usr/bin/env python3
"""Download a small set of pinned source files for internal rights/quality review."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,re,shutil,urllib.parse,urllib.request

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
DEST=ROOT/'data/raw/process_source_quarantine_20261120_v0_2'
RESERVE=35*1024**3
SOURCES=[
 {'id':'SWE-bench/SWE-bench_Verified','revision':'78f471bf655a3137b2e8a75af1501690ec009ec3',
  'license_declared_on_card':None,'local':'swe_bench_verified','files':['data/test-00000-of-00001.parquet','README.md']},
 {'id':'rungalileo/ragbench','revision':'97808f3e5fd16ede40bbff6c2949af8139b2eb7b',
  'license_declared_on_card':'cc-by-4.0','local':'ragbench',
  'files':['emanual/train-00000-of-00001.parquet','emanual/validation-00000-of-00001.parquet',
           'emanual/test-00000-of-00001.parquet','README.md']},
 {'id':'PatronusAI/financebench','revision':'e04404e3a97f69f79c14d42f24981aa1c9c3bcd18',
  'license_declared_on_card':'cc-by-nc-4.0','local':'financebench','files':['financebench_merged.jsonl','README.md']},
]
def fetch(s,rel):
 target=DEST/s['local']/rel;target.parent.mkdir(parents=True,exist_ok=True)
 tmp=target.with_name(target.name+'.partial')
 if target.exists() or tmp.exists():raise FileExistsError(str(target))
 url='https://hf-mirror.com/datasets/'+s['id']+'/resolve/'+s['revision']+'/'+urllib.parse.quote(rel,safe='/')
 req=urllib.request.Request(url,headers={'User-Agent':'function-atomization-source-audit/1'})
 h=hashlib.sha256();size=0
 with urllib.request.urlopen(req,timeout=60) as r:
  length=r.headers.get('Content-Length');etag=(r.headers.get('ETag') or '').strip('"')
  if length and shutil.disk_usage(ROOT).free-int(length)<RESERVE:raise RuntimeError('disk reserve unavailable')
  with tmp.open('xb') as f:
   while True:
    b=r.read(1024*1024)
    if not b:break
    if shutil.disk_usage(ROOT).free-len(b)<RESERVE:raise RuntimeError('disk reserve unavailable')
    f.write(b);h.update(b);size+=len(b)
  if length and size!=int(length):raise RuntimeError('incomplete transfer')
 observed=h.hexdigest()
 if re.fullmatch(r'[0-9a-fA-F]{64}',etag or '') and etag.lower()!=observed:
  raise ValueError('LFS ETag and downloaded sha256 disagree')
 os.link(tmp,target);tmp.unlink()
 return {'file':rel,'status':'downloaded_unreviewed','url':url,'bytes':size,'sha256':observed,
  'response_etag':etag or None,'etag_sha256_verified':bool(re.fullmatch(r'[0-9a-fA-F]{64}',etag or ''))}
def main():
 if shutil.disk_usage(ROOT).free<RESERVE+1024**3:raise RuntimeError('disk reserve unavailable')
 DEST.mkdir(parents=True,exist_ok=False)
 man={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'quarantined_unreviewed',
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'sources':[],
      'warnings':['Upstream dataset license does not establish rights to all constituent material.',
       'SWE-bench Verified dataset-card license is unspecified and repository rights remain unchecked.',
       'None of these files is approved or frozen for evaluation.']}
 for s in SOURCES:
  entry={k:v for k,v in s.items() if k!='files'};entry['files']=[]
  for rel in s['files']:
   try:
    result=fetch(s,rel)
    print('DOWNLOADED',s['id'],rel,result['bytes'],flush=True)
   except Exception as e:
    result={'file':rel,'status':'download_failed','error':type(e).__name__+': '+str(e)[:250]}
    print('ERROR',s['id'],rel,result['error'],flush=True)
   entry['files'].append(result)
  man['sources'].append(entry)
 man['free_gib_after']=round(shutil.disk_usage(ROOT).free/2**30,3)
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(man,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('COMPLETE',str(DEST/'manifest.json'),flush=True)
if __name__=='__main__':main()
