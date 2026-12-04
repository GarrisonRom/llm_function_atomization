#!/usr/bin/env python3
"""Save current GitHub repository-license metadata as leads, not rights approval."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,urllib.request
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
DEST=ROOT/'outputs/data_audits/swe_repo_license_leads_20261120_v0_1'
REPOS=['astropy/astropy','django/django','matplotlib/matplotlib','mwaskom/seaborn',
 'pallets/flask','psf/requests','pydata/xarray','pylint-dev/pylint','pytest-dev/pytest',
 'scikit-learn/scikit-learn','sphinx-doc/sphinx','sympy/sympy','SWE-bench/SWE-bench']
def main():
 DEST.mkdir(parents=True,exist_ok=False)
 result=[]
 for repo in REPOS:
  url='https://api.github.com/repos/'+repo
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'function-source-license-audit/1','Accept':'application/vnd.github+json'})
   with urllib.request.urlopen(req,timeout=20) as r:
    raw=r.read();x=json.loads(raw)
   result.append({'repo':repo,'api_url':url,'status':'retrieved',
    'repository_url':x.get('html_url'),'default_branch':x.get('default_branch'),
    'license_metadata':x.get('license'),'api_response_sha256':hashlib.sha256(raw).hexdigest(),
    'api_checked_utc':datetime.now(timezone.utc).isoformat()})
   print('REPO',repo,(x.get('license') or {}).get('spdx_id'),flush=True)
  except Exception as e:
   result.append({'repo':repo,'api_url':url,'status':'error','error':type(e).__name__+': '+str(e)[:180]})
   print('ERROR',repo,type(e).__name__,flush=True)
 p=DEST/'license_leads.jsonl'
 with p.open('x',encoding='utf8') as f:
  for row in result:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'current_metadata_only_not_rights_clearance',
  'records':len(result),'retrieved':sum(x['status']=='retrieved' for x in result),
  'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  'records_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
  'warnings':['GitHub license metadata describes the current default branch, not each issue base commit.',
   'Repository code licenses do not automatically resolve GitHub issue text rights or dataset compilation license.',
   'No derivative dataset redistribution or use has been approved by this metadata.']}
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('DONE',m['retrieved'],flush=True)
if __name__=='__main__':main()
