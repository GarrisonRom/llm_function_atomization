#!/usr/bin/env python3
"""Compare sketch cosine with raw summed token gradients on blind span pairs."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import random
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'


def atomic(path,obj):
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    tmp.replace(path)


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    root=ROOT/cfg['output_directory']
    refined=root/'unlabeled_structure_refined'
    result_path=refined/'raw_space_cosine_audit.json'
    status=refined/'raw_space_cosine_audit_status.json'
    if result_path.exists() or status.exists(): raise FileExistsError('projection audit already exists')
    summary=json.loads((refined/'summary.json').read_text(encoding='utf8'))
    if summary['status']!='complete' or not summary['label_free']: raise ValueError('blind clusters not frozen')
    with np.load(root/'blind_span_index.npz',allow_pickle=False) as value:
        bag,start,end=[value[k].copy() for k in ('bag_index','start','end')]
    with np.load(refined/'k08_seed20261121_assignments.npz',allow_pickle=False) as value:
        cluster=value['cluster'].copy()
    sketches=np.load(ROOT/cfg['analysis_directory']/'span_sketches.npy',mmap_mode='r',allow_pickle=False)
    norms=np.load(ROOT/cfg['analysis_directory']/'exact_by_step_v0_2/window_norms.npy',mmap_mode='r',allow_pickle=False)
    if sketches.shape!=(len(bag),512) or norms.shape!=(len(bag),): raise ValueError('inconsistent feature shape')
    rng=random.Random(20261123)
    eligible=[i for i in range(len(bag)-1) if cluster[i]>=0 and cluster[i+1]>=0 and bag[i]==bag[i+1]
              and end[i]-start[i]==end[i+1]-start[i+1] and start[i+1]==start[i]+1]
    if len(eligible)<12: raise ValueError('insufficient adjacent windows')
    pairs=[('overlap_neighbors',i,i+1) for i in rng.sample(eligible,12)]
    by_cluster=defaultdict(list)
    for i,c in enumerate(cluster):
        if c>=0: by_cluster[int(c)].append(i)
    all_indices=[i for i,c in enumerate(cluster) if c>=0]
    for kind in ['same_cluster_different_answer','different_cluster_different_answer']:
        for _ in range(12):
            for attempt in range(10000):
                i=rng.choice(all_indices)
                j=rng.choice(by_cluster[int(cluster[i])]) if kind.startswith('same_') else rng.choice(all_indices)
                if bag[i]!=bag[j] and (kind.startswith('same_') or cluster[i]!=cluster[j]): break
            else: raise ValueError('unable to sample distinct-answer pair')
            pairs.append((kind,i,j))
    needed={x for _,i,j in pairs for x in (i,j)}
    records={}
    index=ROOT/cfg['analysis_directory']/'span_index.jsonl.gz'
    with gzip.open(index,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['index'] in needed:
                i=row['index']
                if row['start']!=int(start[i]) or row['end']!=int(end[i]): raise ValueError('span index mismatch')
                path=(ROOT/row['gradient_file']).resolve()
                if not path.is_relative_to((ROOT/cfg['capture_directory']/'sequences').resolve()):
                    raise ValueError('gradient path escapes capture')
                records[i]=(path,int(start[i]),int(end[i]))
    if set(records)!=needed: raise ValueError('missing original span')
    atomic(status,{'status':'running','pairs':len(pairs),'unique_spans':len(needed)})
    begun=time.monotonic()
    try:
        vectors={}
        max_norm_error=0.0
        for n,i in enumerate(sorted(needed)):
            path,a,b=records[i]
            grad=np.load(path,mmap_mode='r',allow_pickle=False)
            vector=np.sum(grad[a:b],axis=0,dtype=np.float64)
            norm=float(np.linalg.norm(vector))
            recorded=float(norms[i])
            if not math.isfinite(norm) or norm<=1e-20 or not math.isfinite(recorded) or recorded<=1e-20:
                raise ValueError('invalid raw gradient norm')
            max_norm_error=max(max_norm_error,abs(norm-recorded)/norm)
            vectors[i]=vector/norm
            if (n+1)%12==0:
                atomic_status={'status':'running','pairs':len(pairs),'unique_spans':len(needed),
                               'completed_spans':n+1,'elapsed_seconds':round(time.monotonic()-begun,1)}
                tmp=status.with_name(status.name+'.partial')
                with tmp.open('x',encoding='utf8') as stream: json.dump(atomic_status,stream)
                tmp.replace(status)
                print('RAW_AUDIT_PROGRESS',n+1,'/',len(needed),flush=True)
        results=[]
        for kind,i,j in pairs:
            x=np.asarray(sketches[i],dtype=np.float64); y=np.asarray(sketches[j],dtype=np.float64)
            approx=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
            exact=float(vectors[i]@vectors[j])
            results.append({'pair_type':kind,'span_a':i,'span_b':j,'exact_cosine':exact,
                            'sketch_cosine':approx,'absolute_error':abs(approx-exact)})
        by={}
        for kind in sorted({x[0] for x in pairs}):
            errors=[r['absolute_error'] for r in results if r['pair_type']==kind]
            by[kind]={'pairs':len(errors),'mean_absolute_error':float(np.mean(errors)),
                      'max_absolute_error':float(np.max(errors))}
        result={'status':'complete','pairs':results,'by_pair_type':by,
                'max_recorded_norm_relative_error':max_norm_error,
                'elapsed_seconds':round(time.monotonic()-begun,1),
                'limitations':['only 36 exploratory pairs; does not guarantee cluster or nearest-neighbor preservation',
                               'raw gradients are saved Q/V LoRA gradients from different SFT checkpoints'],
                'finished_utc':datetime.now(timezone.utc).isoformat()}
        atomic(result_path,result)
        tmp=status.with_name(status.name+'.partial')
        with tmp.open('x',encoding='utf8') as stream: json.dump({'status':'complete'},stream)
        tmp.replace(status)
        print('RAW_AUDIT_COMPLETE',json.dumps(by),flush=True)
    except BaseException as exc:
        tmp=status.with_name(status.name+'.partial')
        with tmp.open('x',encoding='utf8') as stream: json.dump({'status':'failed','error':str(exc),'traceback':traceback.format_exc()},stream)
        tmp.replace(status)
        raise


if __name__=='__main__': main()
