#!/usr/bin/env python3
"""Inventory exact large-file duplicates without changing project data."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,stat,time,traceback

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
OUT=ROOT/'outputs/data_audits/identical_large_files_20261122_v0_1'
MIN_SIZE=1024*1024
SAMPLE_BYTES=65536


def atomic(path,value):
    t=path.with_name(path.name+'.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(t,path)


def metadata(path):
    s=path.lstat()
    if not stat.S_ISREG(s.st_mode) or path.is_symlink():raise ValueError('not regular')
    return {'path':str(path.relative_to(ROOT)),'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,
            'dev':s.st_dev,'inode':s.st_ino,'links':s.st_nlink,'mtime_ns':s.st_mtime_ns,
            'mode':stat.S_IMODE(s.st_mode),'uid':s.st_uid,'gid':s.st_gid}


def checked_hash(path,old,sampled):
    h=sha256();n=old['bytes']
    with path.open('rb') as f:
        if sampled:
            for offset in (0,max(0,n//2-SAMPLE_BYTES//2),max(0,n-SAMPLE_BYTES)):
                f.seek(offset);h.update(f.read(SAMPLE_BYTES))
        else:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    now=metadata(path)
    for key in ('bytes','dev','inode','mtime_ns'):
        if old[key]!=now[key]:raise ValueError('file changed')
    return h.hexdigest()


def main():
    if Path.cwd().resolve()!=ROOT or OUT.exists():raise RuntimeError('unexpected root or output exists')
    OUT.mkdir(parents=True);started=time.monotonic();counts=Counter();skipped=[];by_size=defaultdict(list)
    state=OUT/'status.json';atomic(state,{'status':'enumerating'})
    try:
        for directory,dirs,files in os.walk(ROOT,followlinks=False):
            dirs[:]=[d for d in dirs if not (Path(directory)/d).is_symlink()]
            for filename in files:
                p=Path(directory)/filename
                if p.is_symlink():continue
                try:m=metadata(p)
                except (OSError,ValueError):continue
                if m['bytes']>=MIN_SIZE:
                    by_size[m['bytes']].append(m);counts['eligible_files']+=1
        sample_groups=[]
        for size,members in sorted(by_size.items(),reverse=True):
            if len({(m['dev'],m['inode']) for m in members})<2:continue
            buckets=defaultdict(list)
            for m in members:
                try:h=checked_hash(ROOT/m['path'],m,True)
                except (OSError,ValueError) as e:
                    skipped.append({'path':m['path'],'reason':str(e)});continue
                buckets[h].append(m);counts['sampled_files']+=1
            for h,items in buckets.items():
                if len({(x['dev'],x['inode']) for x in items})>1:sample_groups.append((size,h,items))
            if counts['sampled_files']%300<max(1,len(members)):
                atomic(state,{'status':'sampling','counts':dict(counts),'candidate_sample_groups':len(sample_groups)})
        print('sample groups',len(sample_groups),'sampled',counts['sampled_files'],flush=True)
        atomic(state,{'status':'full_hashing','counts':dict(counts),'sample_groups':len(sample_groups)})
        duplicates=[]
        for size,sample_hash,members in sample_groups:
            buckets=defaultdict(list)
            for m in members:
                try:h=checked_hash(ROOT/m['path'],m,False)
                except (OSError,ValueError) as e:
                    skipped.append({'path':m['path'],'reason':str(e)});continue
                buckets[h].append(m);counts['full_hash_files']+=1;counts['full_hash_bytes']+=size
            for digest,items in buckets.items():
                distinct={(x['dev'],x['inode']) for x in items}
                if len(distinct)>1:
                    d={'sha256':digest,'bytes_per_file':size,'sample_sha256':sample_hash,
                       'distinct_inodes':len(distinct),'files':items}
                    duplicates.append(d);counts['identical_groups']+=1;counts['files_in_identical_groups']+=len(items)
                    counts['logical_bytes_beyond_one_inode']+=size*(len(distinct)-1)
            if counts['full_hash_files']%30<max(1,len(members)):
                atomic(state,{'status':'full_hashing','counts':dict(counts),'sample_groups':len(sample_groups)})
                print('hashed',counts['full_hash_files'],'files, groups',len(duplicates),flush=True)
        target=OUT/'identical_groups.jsonl'
        with target.open('w',encoding='utf8',newline='\n') as f:
            for d in sorted(duplicates,key=lambda x:x['bytes_per_file']*(x['distinct_inodes']-1),reverse=True):
                f.write(json.dumps(d,ensure_ascii=False)+'\n')
        result={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
          'elapsed_seconds':round(time.monotonic()-started,1),'minimum_file_bytes':MIN_SIZE,
          'counts':dict(counts),'skipped_files':skipped,'identical_groups_sha256':sha256(target.read_bytes()).hexdigest(),
          'limitations':['Full SHA-256 equality is checked after sampling for files of equal size.',
                         'Logical duplicates may already share physical extents; byte totals do not establish recoverable disk space.',
                         'Open file descriptors or future writes may affect whether deduplication is safe.',
                         'No files have been modified or removed by this inventory.']}
        atomic(OUT/'manifest.json',result);atomic(state,{'status':'complete','counts':dict(counts)})
        print(json.dumps({'status':'complete','counts':dict(counts),'skipped':len(skipped)},ensure_ascii=False),flush=True)
    except BaseException:
        atomic(state,{'status':'failed','traceback':traceback.format_exc(),'counts':dict(counts)});raise


if __name__=='__main__':main()
