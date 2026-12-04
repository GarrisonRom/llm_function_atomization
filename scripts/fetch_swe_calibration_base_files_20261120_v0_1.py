#!/usr/bin/env python3
"""Fetch selected read-only files at one already reserved calibration commit."""
from pathlib import Path
from datetime import datetime,timezone
import base64,hashlib,json,urllib.parse,urllib.request
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
DEST=ROOT/'data/raw/swe_calibration_seaborn_3187_base_20261120_v0_1'
REPO='mwaskom/seaborn'
COMMIT='22cdfb0c93f8ec78492d87edb810f10cb7f57a31'
FILES={'LICENSE.md':'b5ebba626349f543886619b6007dee5430b3f345',
 'seaborn/_core/plot.py':'8915616b90570e764fd60154a2446110cd2f0b58',
 'seaborn/_core/scales.py':'55874bf2edc0fd125ff1252612e5ce42b32d8590',
 'tests/_core/test_scales.py':'c4b39f5d34004e24eb2228aacc9c16ef2267a69d'}
def git_sha(blob):return hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\x00'+blob).hexdigest()
def main():
 DEST.mkdir(parents=True,exist_ok=False)
 out={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'source_bytes_verified_calibration_only',
  'repo':REPO,'commit':COMMIT,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  'files':[], 'warnings':['License and source inspected only for this base commit; dataset compilation and issue rights remain pending.',
   'No patch or heldout reference is fetched and no code or test is executed.',
   'The seaborn repository belongs to the preselected calibration partition.']}
 for path,expected in FILES.items():
  url='https://api.github.com/repos/'+REPO+'/contents/'+urllib.parse.quote(path,safe='/')+'?ref='+COMMIT
  req=urllib.request.Request(url,headers={'User-Agent':'function-source-audit/1','Accept':'application/vnd.github+json'})
  with urllib.request.urlopen(req,timeout=30) as r:x=json.load(r)
  data=base64.b64decode(x['content'])
  if x.get('sha')!=expected or git_sha(data)!=expected or len(data)!=x.get('size'):
   raise ValueError('Git blob mismatch: '+path)
  target=DEST/path;target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f:f.write(data)
  out['files'].append({'path':path,'git_blob_sha1':expected,'sha256':hashlib.sha256(data).hexdigest(),
   'bytes':len(data),'url':url})
  print('FETCHED',path,len(data),flush=True)
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('DONE',str(DEST),flush=True)
if __name__=='__main__':main()
