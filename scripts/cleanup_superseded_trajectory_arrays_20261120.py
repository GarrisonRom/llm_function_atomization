#!/usr/bin/env python3
"""Remove user-approved raw arrays from the obsolete generated-trajectory run."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=(ROOT/'outputs/experiments/research_reset_v0_1/functional_trajectory_v0_2/observation').resolve()
CLEANUP=ROOT/'outputs/cleanup'
MANIFEST=CLEANUP/'superseded_generated_trajectory_arrays_20261120.json'
JOURNAL=CLEANUP/'superseded_generated_trajectory_arrays_20261120_deleted.jsonl'


def write_json(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('x',encoding='utf8') as out:
        json.dump(obj,out,ensure_ascii=False,indent=2); out.write('\n')
    os.replace(tmp,path)


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(4*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not BASE.is_relative_to(ROOT.resolve()) or not BASE.is_dir(): raise ValueError('invalid observation directory')
    status=json.loads((BASE/'status.json').read_text(encoding='utf8'))
    if status.get('status')!='complete_observation': raise ValueError('source run is not completed')
    CLEANUP.mkdir(parents=True,exist_ok=True)
    if MANIFEST.exists() or JOURNAL.exists(): raise FileExistsError('cleanup record already exists')
    process=subprocess.run(['ps','-eo','pid=,state=,args='],text=True,capture_output=True,check=True)
    if any('functional_trajectory_v0_2' in line and str(os.getpid()) not in line for line in process.stdout.splitlines()):
        raise RuntimeError('source trajectory appears to have an active process')
    try: os.nice(10)
    except OSError: pass
    subprocess.run(['ionice','-c','3','-p',str(os.getpid())],capture_output=True)
    files=[]
    for directory in sorted(BASE.glob('view_*')):
        if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r'view_\d+',directory.name): continue
        for path in sorted(directory.glob('*.npz')):
            if path.is_symlink() or path.parent.resolve()!=directory.resolve(): raise ValueError('unexpected link')
            if path.name!='forward_activations.npz' and not re.fullmatch(r'target_window_\d+\.npz',path.name):
                raise ValueError('unexpected array name: '+path.name)
            if BASE not in path.resolve().parents: raise ValueError('outside approved directory')
            stat=path.stat()
            files.append({'path':str(path.relative_to(ROOT)),'bytes':stat.st_size,
                          'mtime_ns':stat.st_mtime_ns,'inode':stat.st_ino,'sha256':sha(path)})
            if len(files)%200==0: print('CLEANUP_INVENTORY',len(files),round(sum(x['bytes'] for x in files)/2**30,2),flush=True)
    if not files: raise ValueError('no eligible arrays')
    write_json(MANIFEST,{'status':'planned','reason':'user approved deletion of superseded self-generated trajectory arrays',
                         'created_utc':datetime.now(timezone.utc).isoformat(), 'files':files})
    removed=0
    with JOURNAL.open('x',encoding='utf8',newline='\n') as journal:
        for item in files:
            path=ROOT/item['path']; stat=path.stat()
            if path.is_symlink() or BASE not in path.resolve().parents or (stat.st_size,stat.st_mtime_ns,stat.st_ino)!=(item['bytes'],item['mtime_ns'],item['inode']):
                raise RuntimeError('file changed since inventory: '+str(path))
            path.unlink()
            journal.write(json.dumps({'path':item['path'],'bytes':item['bytes'],'sha256':item['sha256']})+'\n')
            journal.flush(); removed+=1
            if removed%200==0: print('CLEANUP_REMOVED',removed,'/',len(files),flush=True)
    write_json(BASE/'raw_arrays_cleanup_20261120.json',{'status':'removed_by_user_approval',
        'manifest':str(MANIFEST.relative_to(ROOT)), 'journal':str(JOURNAL.relative_to(ROOT)),
        'file_count':len(files),'bytes':sum(x['bytes'] for x in files),
        'retained':'generation and observation metadata, status, configuration, and summaries'})
    write_json(MANIFEST,{'status':'complete','reason':'user approved deletion of superseded self-generated trajectory arrays',
        'finished_utc':datetime.now(timezone.utc).isoformat(),'file_count':len(files),'bytes':sum(x['bytes'] for x in files),'files':files})
    print('CLEANUP_COMPLETE','files',len(files),'bytes',sum(x['bytes'] for x in files),flush=True)


if __name__=='__main__': main()
