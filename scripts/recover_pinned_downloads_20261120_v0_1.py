#!/usr/bin/env python3
"""Copy previously downloaded bytes after checking pinned upstream LFS hashes."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,shutil,urllib.request
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
RAW=ROOT/'data/raw'
DEST=RAW/'process_source_recovered_20261120_v0_1'
RESERVE=35*1024**3
SPECS=[
 {'id':'rungalileo/ragbench','revision':'97808f3e5fd16ede40bbff6c2949af8139b2eb7b',
  'folder':'emanual','origin':'process_source_quarantine_20261120_v0_2/ragbench',
  'files':['emanual/train-00000-of-00001.parquet','emanual/validation-00000-of-00001.parquet','emanual/test-00000-of-00001.parquet'],
  'suffix':'.partial','declared_license':'cc-by-4.0'},
 {'id':'rungalileo/ragbench','revision':'97808f3e5fd16ede40bbff6c2949af8139b2eb7b',
  'folder':'cuad','origin':'process_source_quarantine_20261120_v0_1/ragbench',
  'files':['cuad/train-00000-of-00001.parquet'],'suffix':'','declared_license':'cc-by-4.0'},
]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 if shutil.disk_usage(ROOT).free<RESERVE+512*1024**2:raise RuntimeError('disk reserve unavailable')
 DEST.mkdir(parents=True,exist_ok=False,mode=0o700)
 out={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'lfs_hash_verified_source_not_semantically_reviewed',
  'script_sha256':sha(Path(__file__)),'sources':[],
  'warnings':['An HTTP ETag was wrongly treated as a content hash in an earlier download; the pinned repository LFS SHA256 is used here.',
   'Constituent rights, project overlap and scoring remain unreviewed.',
   'Original partials and earlier manifest remain unchanged for provenance.']}
 for s in SPECS:
  url='https://hf-mirror.com/api/datasets/'+s['id']+'/tree/'+s['revision']+'/'+s['folder']+'?recursive=true&expand=true'
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'function-source-audit/1'}),timeout=30) as response:
   entries={x['path']:x for x in json.load(response)}
  row={k:v for k,v in s.items() if k not in ('files','suffix')};row['files']=[];row['metadata_api']=url
  for rel in s['files']:
   src=RAW/s['origin']/(rel+s['suffix']);info=entries[rel];lfs=info.get('lfs') or {}
   expected=lfs.get('oid');size=lfs.get('size')
   got=sha(src)
   if got!=expected or src.stat().st_size!=size:raise ValueError('LFS mismatch '+str(src))
   target=DEST/'ragbench'/rel;target.parent.mkdir(parents=True,exist_ok=True)
   with src.open('rb') as a,target.open('xb') as b:shutil.copyfileobj(a,b,1024*1024)
   if sha(target)!=expected:raise ValueError('copy hash mismatch')
   row['files'].append({'file':rel,'bytes':size,'sha256':got,'upstream_lfs_oid':expected,
                         'origin':str(src.relative_to(ROOT)),'status':'lfs_verified_review_pending'})
   print('RECOVERED',rel,size,flush=True)
  out['sources'].append(row)
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('COMPLETE',str(DEST),flush=True)
if __name__=='__main__':main()
