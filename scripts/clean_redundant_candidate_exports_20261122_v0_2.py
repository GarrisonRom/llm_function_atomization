#!/usr/bin/env python3
"""Remove superseded materialized candidate exports after integrity checks.

Keeps raw data, latest candidates/views, every source/decision index, manifests,
repair proposals, audit reports, experiment artifacts and paused processes.
"""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,shutil,stat,time,traceback

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
BASE=ROOT/'data/processed/functional_atoms'
AUDIT=ROOT/'outputs/data_audits/cloud_cleanup_20261122_v0_2'
OLD=['candidate_repaired_20261122_v0_1','candidate_repaired_20261122_v0_2',
     'candidate_repaired_20261122_v0_3']
OLD_SCOPE='candidate_task_scope_views_20261122_v0_1'
LATEST='candidate_repaired_20261122_v0_5'
LATEST_SCOPE='candidate_task_scope_views_20261122_v0_3'
SCOPES=('literal_rule_controls','synthetic_controls','exam_math_controls','remaining_candidates')


def sha(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_json(path):return json.loads(path.read_text(encoding='utf-8'))


def atomic(path,value):
    t=path.with_name(path.name+'.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(t,path)


def checked_path(path):
    if path.is_symlink() or not path.is_file():raise ValueError('not a regular file: '+str(path))
    if ROOT.resolve()!=ROOT or not path.resolve().is_relative_to(ROOT):raise ValueError('path leaves project: '+str(path))
    return path


def verify(path,expected, label):
    p=checked_path(path);before=p.stat()
    if not stat.S_ISREG(before.st_mode):raise ValueError('not regular: '+str(p))
    if 'bytes' in expected and before.st_size!=expected['bytes']:raise ValueError('size differs: '+str(p))
    h=sha(p);after=p.stat()
    if h!=expected['sha256'] or (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('checksum mismatch or file changed: '+str(p))
    result={'path':str(p.relative_to(ROOT)),'bytes':before.st_size,'sha256':h,
            'device':before.st_dev,'inode':before.st_ino,'mtime_ns':before.st_mtime_ns,
            'allocated_bytes':before.st_blocks*512,'category':label}
    print('verified',result['path'],flush=True)
    return result


def open_targets(paths):
    """Inspect FDs by inode; record one permission-restricted SFTP service."""
    targets={(p.stat().st_dev,p.stat().st_ino):str(p) for p in paths}
    hits=[];uninspectable=[]
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name)==os.getpid():continue
        fd_dir=process/'fd'
        try:fds=list(fd_dir.iterdir())
        except FileNotFoundError:continue
        except PermissionError:raise RuntimeError('cannot inspect process '+process.name)
        for fd in fds:
            try:info=fd.stat()
            except FileNotFoundError:continue
            except PermissionError:
                try:name=(process/'comm').read_text().strip()
                except OSError:raise RuntimeError('cannot identify process with protected file descriptors')
                if name!='sftp-server':raise RuntimeError('cannot inspect fd '+str(fd))
                uninspectable.append({'pid':int(process.name),'process':name,
                                      'reason':'kernel denied access to file descriptors'})
                break
            if (info.st_dev,info.st_ino) in targets:hits.append({'pid':int(process.name),'path':targets[(info.st_dev,info.st_ino)]})
    return hits,uninspectable


def main():
    if AUDIT.exists():raise FileExistsError(AUDIT)
    if Path.cwd().resolve()!=ROOT:raise ValueError('unexpected working directory')
    before=shutil.disk_usage(ROOT);started=time.monotonic()
    AUDIT.mkdir(parents=True)
    results={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'checking',
      'disk_before':{'total_bytes':before.total,'used_bytes':before.used,'free_bytes':before.free},
      'verified_retained':[],'planned_removals':[],'removed':[],
      'limits':['Old JSONL exports are removed; their manifests now describe files that need regeneration.',
                'Original data, all decision/index metadata, current v0_5 dataset and current scope views are retained.',
                'Recreate old materialized JSONL in an isolated directory using saved source inputs and matching export scripts; compare against original manifest hashes before using.',
                'Old gradient arrays, checkpoints, model files and other projects are not part of this cleanup.']}
    audit_path=AUDIT/'manifest.json';atomic(audit_path,results)
    try:
        for name in [LATEST,LATEST_SCOPE]:
            directory=BASE/name;m=load_json(directory/'manifest.json')
            needed=(['candidate_train.jsonl','candidate_validation.jsonl','decisions.sqlite'] if name==LATEST else
                    [f'{split}_{scope}.jsonl' for split in ('train','validation') for scope in SCOPES]+['scope_lineage.sqlite'])
            for fname in needed:
                results['verified_retained'].append(verify(directory/fname,m['outputs'][fname],'latest'))
                atomic(audit_path,results)
        # The original four files and the exact index are required to reconstruct old exports.
        idx=ROOT/'outputs/data_audits/candidate_batch_repair_20261122_v0_1'
        im=load_json(idx/'manifest.json')
        results['verified_retained'].append(verify(idx/'index.sqlite',{'sha256':im['index_sha256'],'bytes':im['index_bytes']},'source_index'))
        for item in im['files']:
            results['verified_retained'].append(verify(ROOT/item['file'],{'sha256':item['sha256']},'original_candidate'))
        for name in OLD:
            d=BASE/name;m=load_json(d/'manifest.json')
            for fname in ('candidate_train.jsonl','candidate_validation.jsonl'):
                results['planned_removals'].append(verify(d/fname,m['outputs'][fname],'superseded_export'))
            results['verified_retained'].append(verify(d/'decisions.sqlite',m['outputs']['decisions.sqlite'],'retained_lineage'))
            atomic(audit_path,results)
        d=BASE/OLD_SCOPE;m=load_json(d/'manifest.json')
        for split in ('train','validation'):
            for scope in SCOPES:
                fname=f'{split}_{scope}.jsonl'
                results['planned_removals'].append(verify(d/fname,m['outputs'][fname],'superseded_scope_view'))
        results['verified_retained'].append(verify(d/'scope_lineage.sqlite',m['outputs']['scope_lineage.sqlite'],'retained_lineage'))
        required_scripts=['export_candidate_batch_repair_20261122_v0_1.py','export_candidate_batch_repair_20261122_v0_2.py',
                          'export_candidate_batch_repair_20261122_v0_3.py','build_candidate_task_scope_views_20261122_v0_1.py']
        if any(not (ROOT/'scripts'/x).is_file() for x in required_scripts):raise ValueError('a reconstruction script is missing')
        files=[ROOT/x['path'] for x in results['planned_removals']]
        hits,uninspectable=open_targets(files)
        if hits:raise RuntimeError('candidate files in use: '+json.dumps(hits))
        results['uninspectable_processes']=uninspectable
        results['limits'].append('The kernel denied inspection of one or more SFTP service file descriptors; those files-in-use cannot be ruled out.')
        results['status']='removing';results['required_rebuild_scripts']=required_scripts
        atomic(audit_path,results)
        for entry in results['planned_removals']:
            p=checked_path(ROOT/entry['path']);st=p.stat()
            if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)!=(entry['device'],entry['inode'],entry['bytes'],entry['mtime_ns']):
                raise RuntimeError('file changed after verification: '+str(p))
            hits,uninspectable=open_targets([p])
            if hits:raise RuntimeError('candidate file now in use: '+json.dumps(hits))
            for item in uninspectable:
                if item not in results['uninspectable_processes']:results['uninspectable_processes'].append(item)
            p.unlink()
            results['removed'].append({**entry,'removed_utc':datetime.now(timezone.utc).isoformat()})
            atomic(audit_path,results)
            print('removed',entry['path'],entry['bytes'],flush=True)
        after=shutil.disk_usage(ROOT)
        results.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),
          elapsed_seconds=round(time.monotonic()-started,1),
          removed_logical_bytes=sum(x['bytes'] for x in results['removed']),
          removed_allocated_bytes=sum(x['allocated_bytes'] for x in results['removed']),
          disk_after={'total_bytes':after.total,'used_bytes':after.used,'free_bytes':after.free},
          disk_free_change_bytes=after.free-before.free)
        atomic(audit_path,results)
        print(json.dumps({'status':'complete','removed_files':len(results['removed']),
                          'removed_logical_bytes':results['removed_logical_bytes'],
                          'free_before':before.free,'free_after':after.free},ensure_ascii=False),flush=True)
    except BaseException:
        results['status']='failed';results['traceback']=traceback.format_exc()
        atomic(audit_path,results);raise


if __name__=='__main__':main()
