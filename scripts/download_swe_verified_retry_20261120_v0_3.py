#!/usr/bin/env python3
"""Download a pinned SWE-bench file in checked ranges; do not execute its code."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil,time,urllib.request
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
DEST=ROOT/'data/raw/swe_bench_verified_quarantine_20261120_v0_3'
REV='78f471bf655a3137b2e8a75af1501690ec009ec3'
REL='data/test-00000-of-00001.parquet'
SIZE=6304616
OID='030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25'
URL=f'https://hf-mirror.com/datasets/SWE-bench/SWE-bench_Verified/resolve/{REV}/{REL}'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 if shutil.disk_usage(ROOT).free<36*1024**3:raise RuntimeError('disk reserve unavailable')
 DEST.mkdir(parents=True,exist_ok=False,mode=0o700)
 tmp=DEST/'data.parquet.partial';final=DEST/'test.parquet'
 pos=0;attempts=0
 with tmp.open('xb') as out:
  while pos<SIZE:
   end=min(SIZE-1,pos+524288-1);last=None
   for attempt in range(3):
    attempts+=1
    try:
     req=urllib.request.Request(URL,headers={'User-Agent':'function-source-audit/1','Range':f'bytes={pos}-{end}'})
     with urllib.request.urlopen(req,timeout=45) as r:
      data=r.read();status=r.status;cr=r.headers.get('Content-Range')
     if status==200 and pos==0 and len(data)==SIZE:
      out.write(data);pos=SIZE;break
     if status!=206 or cr!=f'bytes {pos}-{end}/{SIZE}' or len(data)!=(end-pos+1):
      raise ValueError(f'invalid range status={status} length={len(data)} content_range={cr}')
     out.write(data);pos=end+1;break
    except Exception as e:
     last=e;print('RETRY',pos,attempt,type(e).__name__,str(e)[:140],flush=True)
     if attempt<2:time.sleep(1)
   else:raise RuntimeError('range failed after retries: '+str(last))
   print('BYTES',pos,'/',SIZE,flush=True)
 if sha(tmp)!=OID:raise ValueError('pinned upstream LFS hash mismatch')
 os.link(tmp,final);tmp.unlink()
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'lfs_verified_unreviewed',
  'source_id':'SWE-bench/SWE-bench_Verified','revision':REV,'source_file':REL,
  'url':URL,'bytes':SIZE,'sha256':OID,'upstream_lfs_sha256':OID,'requests':attempts,
  'script_sha256':sha(Path(__file__)),'dataset_card_license':None,
  'warnings':['Dataset card license is unspecified; each repository license is also pending.',
   'Prior exposure and overlap are unverified. No code was executed.']}
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('COMPLETE',str(final),flush=True)
if __name__=='__main__':main()
