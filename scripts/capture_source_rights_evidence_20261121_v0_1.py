#!/usr/bin/env python3
"""Capture source-card and primary licence evidence, not legal determinations."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'outputs/data_audits/source_rights_evidence_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
URLS={
 'ragtruth_hf_api.json':'https://huggingface.co/api/datasets/wandb/RAGTruth-processed',
 'ragtruth_readme_main.md':'https://huggingface.co/datasets/wandb/RAGTruth-processed/raw/main/README.md',
 'ragtruth_upstream_readme.md':'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/README.md',
 'coedit_hf_api.json':'https://huggingface.co/api/datasets/grammarly/coedit',
 'coedit_readme_main.md':'https://huggingface.co/datasets/grammarly/coedit/raw/main/README.md',
 'coedit_upstream_readme.md':'https://raw.githubusercontent.com/grammarly/coedit/main/README.md',
 'coedit_upstream_license.txt':'https://raw.githubusercontent.com/grammarly/coedit/main/LICENSE',
 'hh_hf_api.json':'https://huggingface.co/api/datasets/Anthropic/hh-rlhf',
 'hh_pinned_readme.md':'https://huggingface.co/datasets/Anthropic/hh-rlhf/raw/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/README.md',
 'wikiedits_hf_api.json':'https://huggingface.co/api/datasets/lang-uk/WikiEdits-MultiGEC',
 'wikiedits_pinned_readme.md':'https://huggingface.co/datasets/lang-uk/WikiEdits-MultiGEC/raw/e97c87e8caa49c12999cdf498252406a2115eae2/README.md',
 'multiwoz_pinned_license.txt':'https://raw.githubusercontent.com/budzianowski/multiwoz/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/LICENSE',
 'multiwoz22_pinned_readme.md':'https://raw.githubusercontent.com/budzianowski/multiwoz/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2/README.md',
 'multiwoz_hf_api.json':'https://huggingface.co/api/datasets/pfb30/multi_woz_v22',
 'wikimedia_terms.html':'https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/en',
 'wikimedia_reuse.html':'https://meta.wikimedia.org/wiki/Help:Reusing_Wikimedia_content',
}
LIMIT=3*1024*1024


def fetch(name,url):
 req=urllib.request.Request(url,headers={'User-Agent':'llm-function-atomization-rights-review/1.0'})
 try:
  with urllib.request.urlopen(req,timeout=18) as r:
   b=r.read(LIMIT+1);final=r.geturl();ctype=r.headers.get('Content-Type')
  if len(b)>LIMIT:raise ValueError('response exceeds capture limit')
  (STAGE/name).write_bytes(b)
  return {'file':name,'url':url,'resolved_url':final,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),
          'content_type':ctype,'status':'captured','captured_utc':datetime.now(timezone.utc).isoformat()}
 except Exception as exc:
  return {'file':name,'url':url,'status':'failed','error':type(exc).__name__+': '+str(exc)[:300],
          'captured_utc':datetime.now(timezone.utc).isoformat()}


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('rights evidence output exists')
 STAGE.mkdir(parents=True,exist_ok=False)
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(fetch,n,u) for n,u in URLS.items()]
  result=[x.result() for x in as_completed(futures)]
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'evidence_capture_not_rights_clearance',
    'files':sorted(result,key=lambda x:x['file']),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'warnings':['A repository card or root license can be insufficient for each underlying constituent.',
                'main endpoints are mutable; record current resolved content and distinguish from actual pinned versions.',
                'Failure to fetch is not evidence of a license. No commercial use or public redistribution is authorized by this record.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'captured':sum(x['status']=='captured' for x in result),'failed':sum(x['status']=='failed' for x in result)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
