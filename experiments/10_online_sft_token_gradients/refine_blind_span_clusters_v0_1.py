#!/usr/bin/env python3
"""Continue fitting the predeclared anonymous centers until convergence."""
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'
BASE_SCRIPT=ROOT/'experiments/10_online_sft_token_gradients/cluster_blind_sft_spans_v0_1.py'
spec=importlib.util.spec_from_file_location('unlabeled_cluster_base',BASE_SCRIPT)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def continue_centers(x, weights, initial, max_iterations, threshold):
    centers=initial.clone()
    previous=None
    history=[]
    for iteration in range(max_iterations):
        sim=x@centers.T
        assigned=sim.argmax(dim=1)
        counts=torch.bincount(assigned,minlength=len(centers))
        if bool((counts==0).any()): raise ValueError('empty cluster during refinement')
        changed=1.0 if previous is None else float((assigned!=previous).float().mean())
        total=torch.zeros_like(centers)
        total.index_add_(0,assigned,x*weights[:,None])
        updated,norm=base.normalize(total)
        if bool((norm<1e-12).any()) or not bool(torch.isfinite(updated).all()):
            raise ValueError('invalid refined centroid')
        score=float((weights*sim.gather(1,assigned[:,None])[:,0]).sum()/weights.sum())
        history.append({'iteration':iteration+1,'fraction_changed_windows':changed,'weighted_mean_cosine_before_update':score})
        centers=updated; previous=assigned
        if iteration and changed<threshold: break
    return centers,history


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    root=ROOT/cfg['output_directory']
    source=root/'unlabeled_structure'
    output=root/'unlabeled_structure_refined'
    if output.exists(): raise FileExistsError(str(output))
    summary=json.loads((source/'summary.json').read_text(encoding='utf8'))
    if summary['status']!='complete' or summary['config_sha256']!=base.sha(CONFIG) or summary['script_sha256']!=base.sha(BASE_SCRIPT):
        raise ValueError('original unlabeled fit provenance mismatch')
    provenance=json.loads((root/'blind_index_provenance.json').read_text(encoding='utf8'))
    if provenance['blind_index_sha256']!=base.sha(root/'blind_span_index.npz') or provenance['blind_bags_sha256']!=base.sha(root/'blind_bags.json'):
        raise ValueError('blind index changed')
    sketch_path=ROOT/cfg['analysis_directory']/'span_sketches.npy'
    if provenance['sketch_sha256']!=base.sha(sketch_path): raise ValueError('sketches changed')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<cfg['gpu_min_free_gib']*1024**3:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    with np.load(root/'blind_span_index.npz',allow_pickle=False) as a:
        bag_index,start,end=[a[k].copy() for k in ('bag_index','start','end')]
    bags=json.loads((root/'blind_bags.json').read_text(encoding='utf8'))['bags']
    output.mkdir()
    status=output/'status.json'
    base.atomic(status,{'status':'initializing'})
    begun=time.monotonic()
    try:
        features=torch.tensor(np.asarray(np.load(sketch_path,mmap_mode='r',allow_pickle=False)),device='cuda',dtype=torch.float32)
        features,norms=base.normalize(features)
        valid=(norms>1e-20).cpu().numpy()
        splits=np.asarray([bags[int(i)]['split'] for i in bag_index])
        mask=valid & (splits=='discovery')
        per_bag=np.bincount(bag_index[mask],minlength=len(bags))
        weights=torch.from_numpy((1.0/per_bag[bag_index[mask]]).astype(np.float32)).to('cuda')
        x=features[torch.from_numpy(mask).to('cuda')]
        results=[]; k8_centers=[]
        for setting in cfg['cluster_settings']:
            k,seed=int(setting['k']),int(setting['seed'])
            stem=f'k{k:02d}_seed{seed}'
            initial_path=source/(stem+'_centers.npy')
            initial=torch.from_numpy(np.load(initial_path,allow_pickle=False)).to('cuda')
            if initial.shape!=(k,cfg['sketch_dimensions']): raise ValueError('initial center shape differs')
            base.atomic(status,{'status':'refining','k':k,'seed':seed,'completed_settings':len(results)})
            centers,history=continue_centers(x,weights,initial,500,cfg['cluster_convergence_fraction'])
            if history[-1]['fraction_changed_windows']>=cfg['cluster_convergence_fraction']:
                raise RuntimeError('unlabeled centers did not converge within 500 additional iterations: '+stem)
            similarity=features@centers.T
            top,indices=torch.topk(similarity,k=2,dim=1)
            assign=indices[:,0].cpu().numpy().astype(np.int16)
            own=top[:,0].cpu().numpy().astype(np.float32)
            margin=(top[:,0]-top[:,1]).cpu().numpy().astype(np.float32)
            assign[~valid]=-1; own[~valid]=0; margin[~valid]=0
            np.save(output/(stem+'_centers.npy'),centers.cpu().numpy())
            np.savez_compressed(output/(stem+'_assignments.npz'),cluster=assign,core_cosine=own,margin=margin)
            row={'k':k,'seed':seed,'primary':bool(setting['primary']),'iterations':len(history),
                 'history':history,'initial_center_sha256':base.sha(initial_path),
                 'centers_sha256':base.sha(output/(stem+'_centers.npy')),
                 'assignments_sha256':base.sha(output/(stem+'_assignments.npz')),
                 'clusters':base.cluster_report(assign,own,bag_index,bags,k),
                 'mean_cosine_by_partition':{split:float(np.mean(own[(splits==split)&valid]))
                         for split in ['discovery','development','holdout']}}
            base.atomic(output/(stem+'_summary.json'),row)
            results.append(row)
            if setting['primary']:
                reps=base.representatives(assign,own,margin,bag_index,start,end,bags,cfg['representatives_per_cluster'])
                base.atomic(output/'anonymous_representatives.json',{'representatives':reps,
                    'rule':'discovery answers only; nearest core then margin; max one per answer per cluster; overlap <=2'})
            if k==8: k8_centers.append(centers.detach().clone())
            print('REFINED_UNLABELED',k,seed,'iterations',len(history),'changed',history[-1]['fraction_changed_windows'],flush=True)
        if len(k8_centers)!=2: raise ValueError('expected two 8-cluster initializations')
        sim=(k8_centers[0]@k8_centers[1].T).cpu().numpy()
        ri,ci=linear_sum_assignment(-sim)
        result={'status':'complete','label_free':True,'settings':results,
                'matched_k8_center_cosines':[float(sim[i,j]) for i,j in zip(ri,ci)],
                'source_summary_sha256':base.sha(source/'summary.json'),'config_sha256':base.sha(CONFIG),
                'script_sha256':base.sha(Path(__file__)),'elapsed_seconds':round(time.monotonic()-begun,2),
                'finished_utc':datetime.now(timezone.utc).isoformat(),'limitations':cfg['limitations']}
        base.atomic(output/'summary.json',result)
        base.atomic(status,{'status':'complete','elapsed_seconds':result['elapsed_seconds']})
        print('REFINED_UNLABELED_COMPLETE',json.dumps({'seconds':result['elapsed_seconds'],
              'matched_center_cosines':result['matched_k8_center_cosines']}),flush=True)
    except BaseException as exc:
        base.atomic(status,{'status':'failed_or_interrupted','error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
