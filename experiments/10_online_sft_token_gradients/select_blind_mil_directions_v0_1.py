#!/usr/bin/env python3
"""Select bounded spans after frozen unsupervised clustering and weak MIL.

Every 5..15 candidate was already enumerated before selection. The interval
optimizer below chooses a low-overlap subset; it is not a slicing algorithm.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'
CORE_PATH=ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py'
spec=importlib.util.spec_from_file_location('guided_sft_core_for_mil',CORE_PATH)
core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
OPS=('produce','judge','choose','change')
METHODS=('supervised','unsupervised','random')
BUDGET=3
SCORE_WEIGHTS={'core_similarity_rank':0.49,'other_core_margin_rank':0.21,'answer_class_cluster_coefficient_rank':0.30}
MAX_OVERLAP=2


def rank01(x):
    if len(x)<2: return np.zeros(len(x),dtype=np.float64)
    return (rankdata(x,method='average')-1)/(len(x)-1)


def intervals(ids,start,end):
    ordered=sorted((int(i) for i in ids),key=lambda i:(int(end[i]),int(start[i]),i))
    ends=[int(end[i]) for i in ordered]
    prev=[bisect_right(ends,int(start[i])+MAX_OVERLAP,0,j) for j,i in enumerate(ordered)]
    return ordered,prev


def select_top(ids,scores,start,end,count):
    ordered,prev=intervals(ids,start,end)
    d=np.full((len(ordered)+1,count+1),-np.inf); d[0,0]=0
    take=np.zeros((len(ordered)+1,count+1),dtype=np.bool_)
    for j,i in enumerate(ordered,1):
        d[j]=d[j-1]
        for n in range(1,count+1):
            value=d[prev[j-1],n-1]+scores[i]
            if value>d[j,n]+1e-12:
                d[j,n]=value; take[j,n]=True
    if not np.isfinite(d[-1,count]): raise ValueError('not enough nonoverlapping spans for the budget')
    result=[]; j=len(ordered); n=count
    while n:
        if j<=0: raise ValueError('failed to recover selected windows')
        if take[j,n]: result.append(ordered[j-1]); j=prev[j-1]; n-=1
        else: j-=1
    return result


def select_matched(ids,scores,start,end,lengths):
    types=sorted(set(lengths)); limits=tuple(lengths.count(x) for x in types)
    candidates=[int(i) for i in ids if int(end[i]-start[i]) in types]
    ordered,prev=intervals(candidates,start,end)
    states=list(itertools.product(*(range(n+1) for n in limits)))
    state_index={state:i for i,state in enumerate(states)}
    zero=state_index[tuple(0 for _ in types)]; goal=state_index[limits]
    dp=np.full((len(ordered)+1,len(states)),-np.inf); dp[0,zero]=0
    take=np.zeros((len(ordered)+1,len(states)),dtype=np.bool_)
    previous_state=np.full((len(ordered)+1,len(states)),-1,dtype=np.int16)
    for j,i in enumerate(ordered,1):
        dp[j]=dp[j-1]
        typ=types.index(int(end[i]-start[i]))
        for s,state in enumerate(states):
            if state[typ]==0: continue
            prior=list(state); prior[typ]-=1; old=state_index[tuple(prior)]
            value=dp[prev[j-1],old]+scores[i]
            if value>dp[j,s]+1e-12:
                dp[j,s]=value; take[j,s]=True; previous_state[j,s]=old
    if not np.isfinite(dp[-1,goal]): raise ValueError('matched span lengths cannot fit')
    result=[]; j=len(ordered); state=goal
    while state!=zero:
        if j<=0: raise ValueError('failed to recover matched windows')
        if take[j,state]:
            result.append(ordered[j-1]); state=int(previous_state[j,state]); j=prev[j-1]
        else: j-=1
    if sorted(int(end[i]-start[i]) for i in result)!=sorted(lengths): raise ValueError('length matching failed')
    return result


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8')); root=ROOT/cfg['output_directory']
    out=root/'span_selection_v0_1'; experiment=root/'direction_sft'
    if out.exists() or experiment.exists(): raise FileExistsError('refusing to overwrite selection or training outputs')
    if shutil.disk_usage(root).free<cfg['disk_min_remaining_gib']*1024**3: raise RuntimeError('disk reserve unavailable')
    clusters=root/'unlabeled_structure_refined'; bag_model=root/'weak_bag_classifier'
    frozen=json.loads((clusters/'summary.json').read_text(encoding='utf8'))
    weak=json.loads((bag_model/'summary.json').read_text(encoding='utf8'))
    if frozen['status']!='complete' or not frozen['label_free'] or weak['status']!='complete_exploratory':
        raise ValueError('structure or bag classifier incomplete')
    assign_path=clusters/'k08_seed20261121_assignments.npz'
    if core.sha(assign_path)!=weak['frozen_cluster_sha256']: raise ValueError('cluster assignments changed')
    with np.load(assign_path,allow_pickle=False) as a: assignment,own,margin=[a[k].copy() for k in ('cluster','core_cosine','margin')]
    with np.load(root/'blind_span_index.npz',allow_pickle=False) as a: bag,start,end=[a[k].copy() for k in ('bag_index','start','end')]
    with np.load(bag_model/'answer_level_linear_model.npz',allow_pickle=False) as a: weights=a['weights'].copy()
    bags=json.loads((root/'blind_bags.json').read_text(encoding='utf8'))['bags']
    if weights.shape!=(8,4) or len(bag)!=len(assignment): raise ValueError('classifier or assignment shape differs')
    labels={}
    for line in (bag_model/'answer_predictions.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        if row['split']!='discovery': continue
        if row['actual_function'] not in OPS or bags[row['bag_id']]['split']!='discovery': raise ValueError('invalid discovery label')
        labels[row['bag_id']]=row['actual_function']
    expected={b['bag_id'] for b in bags if b['split']=='discovery'}
    if set(labels)!=expected: raise ValueError('discovery labels incomplete')
    source_index=ROOT/cfg['analysis_directory']/'span_index.jsonl.gz'
    source_prov=json.loads((root/'blind_index_provenance.json').read_text(encoding='utf8'))
    if source_prov['index_sha256']!=core.sha(source_index): raise ValueError('span index changed')
    previous=json.loads((ROOT/'outputs/experiments/research_reset_v0_1/supervised_span_gradient_classifier_v0_1/provenance.json').read_text(encoding='utf8'))
    norm_path=ROOT/cfg['analysis_directory']/'exact_by_step_v0_2/window_norms.npy'
    if previous['exact_norm_array_sha256']!=core.sha(norm_path): raise ValueError('raw window norms changed')
    norms=np.load(norm_path,mmap_mode='r',allow_pickle=False)
    paths={}
    with gzip.open(source_index,'rt',encoding='utf8') as f:
        for line in f:
            row=json.loads(line); i=row['index']; bid=int(bag[i])
            if bid not in expected or bid in paths: continue
            path=(ROOT/row['gradient_file']).resolve()
            if not path.is_relative_to((ROOT/cfg['capture_directory']/'sequences').resolve()): raise ValueError('invalid gradient path')
            paths[bid]=path
    if set(paths)!=expected: raise ValueError('discovery gradient files incomplete')
    old_root=ROOT/'outputs/experiments/research_reset_v0_1/supervised_guided_sft_v0_1'
    old_plan=json.loads((old_root/'plan.json').read_text(encoding='utf8'))
    old_cfg=json.loads((ROOT/'configs/training/supervised_guided_sft_v0_1.json').read_text(encoding='utf8'))
    config_paths={m:ROOT/f'configs/training/unlabeled_mil_sft_{m}_v0_1.json' for m in METHODS}
    configs={m:json.loads(path.read_text(encoding='utf8')) for m,path in config_paths.items()}
    equal_keys=['model','capture_directory','starting_adapter','dataset_directory','operations','other_function',
       'minimum_span_tokens','maximum_span_tokens','maximum_selected_overlap_tokens','train_answers_per_operation',
       'validation_answers_per_operation','other_operation_eval_answers','generation_answers_per_operation',
       'generation_max_new_tokens','batch_size','epochs','learning_rate','weight_decay','gradient_clip_norm',
       'rotation_angle_radians','seed','gpu_max_memory_fraction','gpu_min_free_gib','disk_min_remaining_gib']
    if any(configs[m][k]!=old_cfg[k] for m in METHODS for k in equal_keys):
        raise ValueError('controlled SFT settings differ from the baseline')
    if old_plan['status']!='prepared' or old_plan['script_sha256']!=core.sha(CORE_PATH):
        raise ValueError('baseline training plan or code changed')
    for method in METHODS:
        expected_out=experiment/(method+'_selected')
        if ROOT/configs[method]['output_directory']!=expected_out: raise ValueError('unexpected training output location')
    out.mkdir(); experiment.mkdir()
    status=out/'status.json'; begun=time.monotonic()
    core.atomic_json(status,{'status':'selecting','completed_answers':0,'total_answers':len(expected)})
    try:
        coordinates=json.loads((ROOT/cfg['capture_directory']/'parameter_coordinates.json').read_text(encoding='utf8'))
        if coordinates['selected_count']!=coordinates['total_trainable_count']: raise ValueError('incomplete coordinate layout')
        size=coordinates['selected_count']
        sums={m:{op:np.zeros(size,dtype=np.float64) for op in OPS} for m in METHODS}
        counts=Counter(); rows=[]; answer_summary=[]
        for bid in sorted(expected):
            op=labels[bid]; cls=OPS.index(op)
            ids=np.flatnonzero(bag==bid)
            if (assignment[ids]<0).any() or len(ids)<BUDGET: raise ValueError('invalid candidate windows in discovery answer')
            e=weights[assignment[ids],cls]-np.mean(np.delete(weights[assignment[ids]],cls,axis=1),axis=1)
            core_rank=rank01(own[ids]); margin_rank=rank01(margin[ids]); evidence_rank=rank01(e)
            unsup_local=0.7*core_rank+0.3*margin_rank
            supervised_local=0.7*unsup_local+0.3*evidence_rank
            seed=int(hashlib.sha256(('random|20261123|'+bags[bid]['answer_hash']).encode('utf8')).hexdigest()[:16],16)
            random_local=np.random.default_rng(seed).random(len(ids))
            scores={}
            for method,local in [('supervised',supervised_local),('unsupervised',unsup_local),('random',random_local)]:
                full=np.zeros(len(bag),dtype=np.float64); full[ids]=local; scores[method]=full
            chosen={}
            chosen['supervised']=select_top(ids,scores['supervised'],start,end,BUDGET)
            lengths=[int(end[i]-start[i]) for i in chosen['supervised']]
            for method in ('unsupervised','random'):
                chosen[method]=select_matched(ids,scores[method],start,end,lengths)
            n=bags[bid]['target_tokens_excluding_eos']
            coefficients=np.zeros((len(METHODS),n+1),dtype=np.float64)
            for mi,method in enumerate(METHODS):
                if len(chosen[method])!=BUDGET: raise ValueError('selection budget differs')
                for a,i in enumerate(chosen[method]):
                    if any(max(0,min(int(end[i]),int(end[j]))-max(int(start[i]),int(start[j])))>MAX_OVERLAP
                           for j in chosen[method][:a]): raise ValueError('selected windows overlap too much')
                    norm=float(norms[i])
                    if not np.isfinite(norm) or norm<=1e-20: raise ValueError('invalid selected original gradient norm')
                    coefficients[mi,int(start[i])]+=1/(BUDGET*norm)
                    coefficients[mi,int(end[i])]-=1/(BUDGET*norm)
                    rows.append({'method':method,'bag_id':bid,'operation':op,'span_index':i,'start':int(start[i]),
                                 'end':int(end[i]),'length':int(end[i]-start[i]),'anonymous_cluster':int(assignment[i]),
                                 'core_cosine':float(own[i]),'other_core_margin':float(margin[i]),
                                 'selection_score':float(scores[method][i]),'original_gradient_norm':norm})
            coefficients=np.cumsum(coefficients[:,:-1],axis=1).astype(np.float32)
            data=np.load(paths[bid],mmap_mode='r',allow_pickle=False)
            if data.shape!=(n+1,size) or data.dtype!=np.float32: raise ValueError('raw gradient shape mismatch')
            vectors=coefficients@data[:n]
            if not np.isfinite(vectors).all(): raise ValueError('nonfinite answer direction')
            for mi,method in enumerate(METHODS): sums[method][op]+=vectors[mi].astype(np.float64)
            counts[op]+=1
            answer_summary.append({'bag_id':bid,'operation':op,'lengths':sorted(lengths),
                                   'selected':{m:[int(i) for i in chosen[m]] for m in METHODS}})
            if len(answer_summary)%8==0:
                core.atomic_json(status,{'status':'selecting','completed_answers':len(answer_summary),
                    'total_answers':len(expected),'elapsed_seconds':round(time.monotonic()-begun,1)})
                print('MIL_SELECTION_PROGRESS',len(answer_summary),'/',len(expected),flush=True)
        if any(counts[op]<8 for op in OPS): raise ValueError('insufficient discovery answers per operation')
        directions={m:{op:core.unit(-sums[m][op]/counts[op],m+'/'+op).astype(np.float32) for op in OPS} for m in METHODS}
        with (out/'selected_windows.jsonl').open('x',encoding='utf8',newline='\n') as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        for method in METHODS:
            dest=experiment/(method+'_selected'); dest.mkdir()
            np.savez(dest/'directions.npz',**directions[method])
            plan=dict(old_plan)
            plan.update({'status':'prepared','config_sha256':core.sha(config_paths[method]),
               'script_sha256':core.sha(CORE_PATH),'directions_sha256':core.sha(dest/'directions.npz'),
               'selection_script_sha256':core.sha(Path(__file__)),'selection_sha256':core.sha(out/'selected_windows.jsonl'),
               'baseline_plan_sha256':core.sha(old_root/'plan.json'),'limitations':configs[method]['limitations']})
            core.atomic_json(dest/'plan.json',plan)
        cosines={op:{a:{b:float(np.dot(directions[a][op].astype(np.float64),directions[b][op].astype(np.float64)))
                       for b in METHODS} for a in METHODS} for op in OPS}
        report={'status':'complete','fit_partition':'discovery_only','answers_by_function':dict(counts),
            'selected_windows':len(rows),'per_answer_budget':BUDGET,'max_overlap_tokens':MAX_OVERLAP,
            'score':'0.49*rank(core cosine)+0.21*rank(margin to other anonymous centers)+0.30*rank(answer-class cluster coefficient)',
            'unsupervised_score':'0.7*rank(core cosine)+0.3*rank(margin to other anonymous centers)',
            'matching':'same answer and length multiset; random scores optimized over feasible intervals are not uniform over subsets',
            'selection_algorithm':'weighted interval subset selection over already enumerated spans',
            'direction':'negative, unit-normalized equal-answer mean of per-answer means of unit original span gradient sums',
            'direction_cosines':cosines,'answers':answer_summary,'configuration_sha256':core.sha(CONFIG),
            'weak_model_sha256':core.sha(bag_model/'answer_level_linear_model.npz'),
            'cluster_assignments_sha256':core.sha(assign_path),'script_sha256':core.sha(Path(__file__)),
            'elapsed_seconds':round(time.monotonic()-begun,2),'finished_utc':datetime.now(timezone.utc).isoformat(),
            'limitations':cfg['limitations']+['One fixed budget, score formula and random score set; weak-label coefficients are not span truth.']}
        core.atomic_json(out/'summary.json',report); core.atomic_json(status,{'status':'complete'})
        print('MIL_SELECTION_COMPLETE',json.dumps({'answers':dict(counts),'windows':len(rows),'cosines':cosines}),flush=True)
    except BaseException as exc:
        core.atomic_json(status,{'status':'failed','error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
