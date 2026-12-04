#!/usr/bin/env python3
"""Pool normalized raw span gradients to one original-coordinate vector per answer.

All spans are included equally; no function labels, texts, or classifier scores
are used. This produces a separate answer-level feature for locating classifier
signals in LoRA coordinates; it does not replace the frozen cluster histogram.
"""
from datetime import datetime,timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic(path,obj):
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
    os.replace(tmp,path)


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    root=ROOT/cfg['output_directory']; out=root/'pooled_raw_bag_gradients'
    if out.exists(): raise FileExistsError(str(out))
    if shutil.disk_usage(root).free<(cfg['disk_min_remaining_gib']+3)*1024**3:
        raise RuntimeError('disk reserve unavailable for pooled raw vectors')
    frozen=json.loads((root/'unlabeled_structure_refined/summary.json').read_text(encoding='utf8'))
    if frozen['status']!='complete' or not frozen['label_free']: raise ValueError('unlabeled fit incomplete')
    bags=json.loads((root/'blind_bags.json').read_text(encoding='utf8'))['bags']
    with np.load(root/'blind_span_index.npz',allow_pickle=False) as data:
        bag,start,end=[data[k].copy() for k in ('bag_index','start','end')]
    norm_path=ROOT/cfg['analysis_directory']/'exact_by_step_v0_2/window_norms.npy'
    norms=np.load(norm_path,mmap_mode='r',allow_pickle=False)
    coordinate_path=ROOT/cfg['capture_directory']/'parameter_coordinates.json'
    coords=json.loads(coordinate_path.read_text(encoding='utf8'))
    size=coords['selected_count']
    if len(norms)!=len(bag) or size!=coords['total_trainable_count']:
        raise ValueError('norm or coordinate shape mismatch')
    paths={}
    source=ROOT/cfg['analysis_directory']/'span_index.jsonl.gz'
    provenance=json.loads((root/'blind_index_provenance.json').read_text(encoding='utf8'))
    previous=json.loads((ROOT/'outputs/experiments/research_reset_v0_1/supervised_span_gradient_classifier_v0_1/provenance.json').read_text(encoding='utf8'))
    if (provenance['index_sha256']!=sha(source) or previous['exact_norm_array_sha256']!=sha(norm_path) or
            previous['coordinate_sha256']!=sha(coordinate_path)):
        raise ValueError('source index, norm array, or coordinates changed')
    with gzip.open(source,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line); i=row['index']; bid=int(bag[i])
            if bid in paths: continue
            p=(ROOT/row['gradient_file']).resolve()
            if not p.is_relative_to((ROOT/cfg['capture_directory']/'sequences').resolve()): raise ValueError('invalid gradient path')
            paths[bid]=p
    if len(paths)!=len(bags): raise ValueError('missing captured answer')
    out.mkdir()
    status=out/'status.json'; begun=time.monotonic()
    atomic(status,{'status':'pooling','completed_answers':0,'total_answers':len(bags)})
    try:
        dest=np.lib.format.open_memmap(out/'answer_directions.npy.partial',mode='w+',dtype=np.float32,shape=(len(bags),size))
        magnitudes=[]
        for bid,info in enumerate(bags):
            ids=np.flatnonzero(bag==bid)
            values=np.asarray(norms[ids],dtype=np.float64)
            if not len(ids) or not np.isfinite(values).all() or np.any(values<=1e-20):
                raise ValueError('nonfinite or zero original span norm in bag '+str(bid))
            n=info['target_tokens_excluding_eos']
            coeff=np.zeros(n+1,dtype=np.float64)
            np.add.at(coeff,start[ids],1.0/values/len(ids))
            np.add.at(coeff,end[ids],-1.0/values/len(ids))
            coeff=np.cumsum(coeff[:-1]).astype(np.float32)
            data=np.load(paths[bid],mmap_mode='r',allow_pickle=False)
            if data.shape!=(n+1,size) or data.dtype!=np.float32: raise ValueError('raw gradient shape mismatch')
            vector=coeff@data[:n]
            norm=float(np.linalg.norm(vector.astype(np.float64)))
            if not np.isfinite(vector).all() or not np.isfinite(norm) or norm<=1e-20:
                raise ValueError('invalid pooled raw answer direction')
            dest[bid]=vector/norm
            magnitudes.append(norm)
            if (bid+1)%8==0:
                dest.flush()
                atomic(status,{'status':'pooling','completed_answers':bid+1,'total_answers':len(bags),
                               'elapsed_seconds':round(time.monotonic()-begun,1)})
                print('POOL_RAW_BAG_PROGRESS',bid+1,'/',len(bags),flush=True)
        dest.flush(); del dest
        os.replace(out/'answer_directions.npy.partial',out/'answer_directions.npy')
        atomic(out/'summary.json',{'status':'complete','answers':len(bags),'coordinates':size,
             'definition':'unit(equal-window mean of unit(raw span gradient sums)); all 5..15 token windows',
             'no_function_labels_used':True,'pooled_norms_before_last_normalization':magnitudes,
             'config_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
             'span_index_sha256':sha(source),'span_norms_sha256':sha(norm_path),'coordinates_sha256':sha(coordinate_path),
             'elapsed_seconds':round(time.monotonic()-begun,2),'finished_utc':datetime.now(timezone.utc).isoformat(),
             'limitations':cfg['limitations']})
        atomic(status,{'status':'complete','completed_answers':len(bags)})
        print('POOL_RAW_BAG_COMPLETE',len(bags),round(time.monotonic()-begun,1),flush=True)
    except BaseException as exc:
        atomic(status,{'status':'failed','error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
