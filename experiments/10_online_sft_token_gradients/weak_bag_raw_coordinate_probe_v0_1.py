#!/usr/bin/env python3
"""Fit an answer-level linear probe on frozen cluster histograms and raw LoRA gradients.

The fitted model uses one weak function label per answer. Kernel fitting is
equivalent to an L2-regularized linear model in the original input coordinates;
its weight is reconstructed before layer and coordinate analysis.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import time
import traceback

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'
HELPER=ROOT/'experiments/10_online_sft_token_gradients/weak_bag_cluster_classifier_v0_1.py'
spec=importlib.util.spec_from_file_location('weak_bag_helper',HELPER)
helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
OPS=helper.OPS


def fit_kernel(kernel,y,alpha):
    n=len(y); classes=len(OPS)
    def objective(flat):
        coef=flat[:n*classes].reshape(n,classes); intercept=flat[n*classes:]
        projected=kernel@coef
        logits=projected+intercept
        probs=np.exp(logits-logsumexp(logits,axis=1)[:,None])
        loss=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(n),y]))
        probs[np.arange(n),y]-=1
        grad=kernel@(probs/n+alpha*coef)
        return loss+.5*alpha*float(np.sum(coef*projected)),np.concatenate([grad.ravel(),probs.mean(axis=0)])
    result=minimize(objective,np.zeros(n*classes+classes),jac=True,method='L-BFGS-B',
                    options={'maxiter':2000,'ftol':1e-11,'gtol':1e-7,'maxcor':15})
    if not result.success or not np.isfinite(result.x).all(): raise RuntimeError('kernel fit failed: '+str(result.message))
    return result.x[:n*classes].reshape(n,classes),result.x[n*classes:],int(result.nit)


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8')); root=ROOT/cfg['output_directory']
    source=root/'pooled_raw_bag_gradients'; bag_model=root/'weak_bag_classifier'; out=root/'weak_raw_coordinate_probe'
    if out.exists(): raise FileExistsError('refusing to overwrite '+str(out))
    pool_summary=json.loads((source/'summary.json').read_text(encoding='utf8'))
    bag_summary=json.loads((bag_model/'summary.json').read_text(encoding='utf8'))
    if pool_summary['status']!='complete' or bag_summary['status']!='complete_exploratory':
        raise ValueError('pooled gradients or bag model are incomplete')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<cfg['gpu_min_free_gib']*1024**3:
        raise RuntimeError('insufficient GPU memory')
    with np.load(bag_model/'bag_features.npz',allow_pickle=False) as val:
        clusters=val['cluster_histogram'].copy().astype(np.float64)
        y=val['labels'].copy(); split=val['split_codes'].copy()
    raw_path=source/'answer_directions.npy'
    pooled=np.load(raw_path,mmap_mode='r',allow_pickle=False)
    if pooled.shape!=(len(y),pool_summary['coordinates']) or clusters.shape!=(len(y),8):
        raise ValueError('answer feature shape mismatch')
    coord_path=ROOT/cfg['capture_directory']/'parameter_coordinates.json'
    coord=json.loads(coord_path.read_text(encoding='utf8'))
    if helper.sha(coord_path)!=pool_summary['coordinates_sha256']: raise ValueError('coordinate layout changed')
    groups=defaultdict(list)
    modules=defaultdict(list)
    for block in coord['coordinates']:
        match=re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.',block['name'])
        if not match: raise ValueError('unexpected parameter group')
        groups[int(match.group(1))].append(block)
        modules[match.group(2)+'.lora_'+match.group(3)].append(block)
    train=np.flatnonzero(split==0); dev=np.flatnonzero(split==1); hold=np.flatnonzero(split==2)
    if set(y[train])!=set(range(4)) or set(y[dev])!=set(range(4)) or set(y[hold])!=set(range(4)):
        raise ValueError('a partition lacks a function label')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction']); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(); status=out/'status.json'; begun=time.monotonic()
    helper.atomic(status,{'status':'reading_pooled_gradients'})
    try:
        raw=torch.tensor(np.asarray(pooled),device='cuda',dtype=torch.float32)
        if not bool(torch.isfinite(raw).all()): raise ValueError('nonfinite pooled raw gradient')
        norms=torch.linalg.vector_norm(raw,dim=1).cpu().numpy()
        if np.max(np.abs(norms-1))>1e-3: raise ValueError('pooled answer gradients not unit length')
        helper.atomic(status,{'status':'computing_exact_answer_gram'})
        gram=(raw@raw.T).cpu().numpy().astype(np.float64)+clusters@clusters.T
        gram=(gram+gram.T)/2
        ktrain=gram[np.ix_(train,train)]
        min_eigen=float(np.linalg.eigvalsh(ktrain).min())
        if min_eigen < -1e-5: raise ValueError('answer Gram matrix is not numerically positive semidefinite')
        helper.atomic(status,{'status':'fitting_answer_level_probe'})
        tuning=[]
        for alpha in (0.0001,0.001,0.01,0.1):
            coef,intercept,nit=fit_kernel(ktrain,y[train],alpha)
            dev_pred=np.argmax(gram[np.ix_(dev,train)]@coef+intercept,axis=1)
            result=helper.metrics(y[dev],dev_pred)
            tuning.append({'l2':alpha,'development_macro_f1':result['macro_f1'],
                           'development_accuracy':result['accuracy'],'iterations':nit,
                           'coef':coef,'intercept':intercept})
        best=max(tuning,key=lambda x:(x['development_macro_f1'],x['development_accuracy'],x['l2']))
        coef=best['coef']; intercept=best['intercept']
        raw_weights=raw[torch.from_numpy(train).to('cuda')].T@torch.tensor(coef,device='cuda',dtype=torch.float32)
        hist_weights=clusters[train].T@coef
        direct=(raw@raw_weights).cpu().numpy().astype(np.float64)+clusters@hist_weights+intercept
        dual=gram[:,train]@coef+intercept
        reconstruct_error=float(np.max(np.abs(direct-dual)))
        if reconstruct_error>1e-3: raise ValueError('direct coordinate reconstruction differs from kernel scores')
        pred=np.argmax(direct,axis=1)
        metrics={name:helper.metrics(y[ids],pred[ids]) for name,ids in [('discovery',train),('development',dev),('holdout',hold)]}
        np.save(out/'raw_coordinate_weights.npy',raw_weights.cpu().numpy())
        np.savez(out/'cluster_weights_and_intercept.npz',cluster_weights=hist_weights,intercept=intercept)
        helper.atomic(status,{'status':'analyzing_layers_and_coordinates'})
        held=raw[torch.from_numpy(hold).to('cuda')]
        baseline=direct[hold]
        by_layer={}; by_module={}
        def ablate(blocks):
            contribution=torch.zeros((len(hold),len(OPS)),device='cuda')
            for block in blocks:
                a,z=block['start'],block['end']
                contribution += held[:,a:z]@raw_weights[a:z]
            removed=contribution.cpu().numpy().astype(np.float64)
            guesses=np.argmax(baseline-removed,axis=1)
            return {'holdout_accuracy_after_zeroing':float(np.mean(guesses==y[hold])),
                    'prediction_changes':int(np.sum(guesses!=pred[hold])),
                    'mean_absolute_removed_logit_contribution':float(np.mean(np.abs(removed)))}
        for layer,blocks in sorted(groups.items()): by_layer[str(layer)]=ablate(blocks)
        for name,blocks in sorted(modules.items()): by_module[name]=ablate(blocks)
        coordinate_ends=[block['end'] for block in coord['coordinates']]
        import bisect
        examples=[]
        for pos,idx in enumerate(hold):
            true=int(y[idx]); chosen=int(pred[idx])
            competitor=true if chosen!=true else int(np.argsort(-direct[idx])[1])
            contrib=held[pos]*(raw_weights[:,chosen]-raw_weights[:,competitor])
            top=torch.topk(contrib.abs(),k=10).indices.cpu().numpy()
            positions=[]
            for raw_index in top:
                flat=int(raw_index); block=coord['coordinates'][bisect.bisect_right(coordinate_ends,flat)]
                positions.append({'parameter':block['name'],
                    'position':[int(x) for x in np.unravel_index(flat-block['start'],block['shape'])],
                    'signed_contribution':float(contrib[flat])})
            examples.append({'bag_id':int(idx),'actual':OPS[true],'predicted':OPS[chosen],'compared_to':OPS[competitor],
                'full_logit_difference':float(direct[idx,chosen]-direct[idx,competitor]),
                'raw_coordinate_contribution_sum':float(contrib.sum()),
                'cluster_contribution':float(clusters[idx]@(hist_weights[:,chosen]-hist_weights[:,competitor])),
                'intercept_difference':float(intercept[chosen]-intercept[competitor]),
                'largest_absolute_coordinate_contributions':positions})
        with (out/'holdout_coordinate_explanations.jsonl').open('x',encoding='utf8',newline='\n') as f:
            for row in examples: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        tuning_clean=[{k:item[k] for k in ('l2','development_macro_f1','development_accuracy','iterations')} for item in tuning]
        result={'status':'complete_exploratory','model':'answer-level linear probe on raw pooled SFT gradients plus frozen cluster proportions',
                'span_ground_truth_labels_used':False,'tuning':tuning_clean,'selected_l2':best['l2'],
                'metrics':metrics,'heldout_layer_ablation':by_layer,'heldout_module_ablation':by_module,
                'direct_vs_kernel_max_score_error':reconstruct_error,'training_gram_min_eigenvalue':min_eigen,
                'raw_feature_sha256':helper.sha(raw_path),'coordinate_sha256':helper.sha(coord_path),
                'script_sha256':helper.sha(Path(__file__)),'elapsed_seconds':round(time.monotonic()-begun,2),
                'limitations':cfg['limitations']+['Zeroing coordinate blocks changes the classifier input distribution; effects indicate probe sensitivity, not causal model function.',
                   'Coordinates belong to Q/V LoRA parameterization; they are not directly base-model neurons.',
                   'Cluster and task/source labels remain confounded in the available data.'],
                'finished_utc':datetime.now(timezone.utc).isoformat()}
        helper.atomic(out/'summary.json',result); helper.atomic(status,{'status':'complete'})
        print('RAW_COORDINATE_PROBE_COMPLETE',json.dumps({'holdout':metrics['holdout'],
              'reconstruction_error':reconstruct_error,'l2':best['l2']}),flush=True)
    except BaseException as exc:
        helper.atomic(status,{'status':'failed','error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
