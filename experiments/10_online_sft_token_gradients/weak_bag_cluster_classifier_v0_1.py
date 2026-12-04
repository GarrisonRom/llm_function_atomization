#!/usr/bin/env python3
"""Answer-level weak supervision on frozen, label-free span clusters.

The only labels used for fitting are one operation label per complete answer.
Individual spans are never assigned a ground-truth operation label.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/unlabeled_span_mil_v0_1.json'
OPS=('produce','judge','choose','change')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''): h.update(part)
    return h.hexdigest()


def answer_hash(sid):
    return hashlib.sha256(('answer|'+sid).encode('utf8')).hexdigest()


def atomic(path,obj):
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    tmp.replace(path)


def softmax_fit(x,y,regularization):
    n,d=x.shape
    classes=len(OPS)
    def objective(flat):
        w=flat[:d*classes].reshape(d,classes)
        b=flat[d*classes:]
        logits=x@w+b
        loss=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(n),y]))
        probabilities=np.exp(logits-logsumexp(logits,axis=1)[:,None])
        probabilities[np.arange(n),y]-=1
        grad_w=(x.T@probabilities)/n+regularization*w
        grad_b=probabilities.mean(axis=0)
        return loss+.5*regularization*float(np.sum(w*w)),np.concatenate([grad_w.ravel(),grad_b])
    res=minimize(objective,np.zeros(d*classes+classes,dtype=np.float64),jac=True,method='L-BFGS-B',
                 options={'maxiter':1000,'ftol':1e-11,'gtol':1e-7})
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError('answer-level classifier failed to converge: '+str(res.message))
    return res.x[:d*classes].reshape(d,classes),res.x[d*classes:]


def metrics(truth,pred):
    matrix=np.zeros((len(OPS),len(OPS)),dtype=np.int64)
    for actual,guess in zip(truth,pred,strict=True): matrix[int(actual),int(guess)]+=1
    if not len(truth): raise ValueError('empty evaluation split')
    classes={}
    f1=[]
    for i,op in enumerate(OPS):
        tp=int(matrix[i,i]); fn=int(matrix[i,:].sum()-tp); fp=int(matrix[:,i].sum()-tp)
        tn=int(matrix.sum()-tp-fn-fp)
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else None
        score=2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0.0
        classes[op]={'n':tp+fn,'true_positive':tp,'false_negative':fn,'false_positive':fp,'true_negative':tn,
                     'precision':precision,'recall':recall,'false_positive_rate':fp/(fp+tn) if fp+tn else None,'f1':score}
        f1.append(score)
    return {'n':len(truth),'accuracy':float(np.mean(np.asarray(truth)==np.asarray(pred))),
            'macro_f1':float(np.mean(f1)),'class_order':list(OPS),'confusion_rows_actual_columns_predicted':matrix.tolist(),
            'classes':classes}


def fit_with_dev(x,y,splits):
    fit=splits=='discovery'; val=splits=='development'
    if set(y[fit])!=set(range(len(OPS))): raise ValueError('discovery split lacks a functionality class')
    if set(y[val])!=set(range(len(OPS))): raise ValueError('development split lacks a functionality class')
    options=[]
    for alpha in (0.001,0.01,0.1,1.0):
        w,b=softmax_fit(x[fit],y[fit],alpha)
        val_metrics=metrics(y[val],np.argmax(x[val]@w+b,axis=1))
        options.append({'l2':alpha,'development_macro_f1':val_metrics['macro_f1'],
                        'development_accuracy':val_metrics['accuracy'],'w':w,'b':b})
    best=max(options,key=lambda r:(r['development_macro_f1'],r['development_accuracy'],r['l2']))
    info=[{k:r[k] for k in ['l2','development_macro_f1','development_accuracy']} for r in options]
    return best['w'],best['b'],info,best['l2']


def token_naive_bayes(meta,y,splits):
    train=np.flatnonzero(splits=='discovery')
    vocab=set(t for i in train for t in meta[i]['target_token_ids'])
    if not vocab: raise ValueError('empty training vocabulary')
    counts=[Counter() for _ in OPS]; totals=np.zeros(len(OPS),dtype=np.int64); prior=np.zeros(len(OPS),dtype=np.int64)
    for i in train:
        c=int(y[i]); counts[c].update(meta[i]['target_token_ids']); totals[c]+=len(meta[i]['target_token_ids']); prior[c]+=1
    if (prior==0).any(): raise ValueError('missing class for text baseline')
    pred=[]
    for item in meta:
        seen=Counter(t for t in item['target_token_ids'] if t in vocab)
        scores=[math.log(prior[c]/prior.sum())+sum(n*math.log((counts[c][t]+1)/(totals[c]+len(vocab)))
                for t,n in seen.items()) for c in range(len(OPS))]
        pred.append(int(np.argmax(scores)))
    return np.asarray(pred)


def categorical_features(meta,train_mask):
    keys=('source_dataset','task_family','source_domain','step')
    levels={key:sorted({str(meta[i][key]) for i in np.flatnonzero(train_mask)}) for key in keys}
    columns=[(key,level) for key in keys for level in levels[key]]
    x=np.zeros((len(meta),len(columns)+1),dtype=np.float64)
    for i,row in enumerate(meta):
        for j,(key,level) in enumerate(columns): x[i,j]=float(str(row[key])==level)
        x[i,-1]=math.log1p(len(row['target_token_ids']))
    # The length scale is derived only from discovery answers.
    mean=float(np.mean(x[train_mask,-1])); std=float(np.std(x[train_mask,-1])) or 1.0
    x[:,-1]=(x[:,-1]-mean)/std
    return x,columns


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    root=ROOT/cfg['output_directory']; structure=root/'unlabeled_structure_refined'; out=root/'weak_bag_classifier'
    if out.exists(): raise FileExistsError('refusing to overwrite '+str(out))
    frozen=json.loads((structure/'summary.json').read_text(encoding='utf8'))
    audit=json.loads((structure/'raw_space_cosine_audit.json').read_text(encoding='utf8'))
    if frozen['status']!='complete' or not frozen['label_free'] or audit['status']!='complete':
        raise ValueError('unlabeled structure or raw-gradient audit incomplete')
    setting=next(x for x in frozen['settings'] if x['primary'])
    assignment_path=structure/'k08_seed20261121_assignments.npz'
    if sha(assignment_path)!=setting['assignments_sha256']: raise ValueError('frozen cluster assignment changed')
    blind_prov=json.loads((root/'blind_index_provenance.json').read_text(encoding='utf8'))
    source_index=ROOT/cfg['analysis_directory']/'span_index.jsonl.gz'
    if blind_prov['index_sha256']!=sha(source_index): raise ValueError('source index changed')
    bags=json.loads((root/'blind_bags.json').read_text(encoding='utf8'))['bags']
    with np.load(root/'blind_span_index.npz',allow_pickle=False) as value: bag_index=value['bag_index'].copy()
    with np.load(assignment_path,allow_pickle=False) as value: cluster=value['cluster'].copy()
    if len(cluster)!=len(bag_index): raise ValueError('cluster rows differ')
    features=np.zeros((len(bags),8),dtype=np.float64)
    usable=cluster>=0
    np.add.at(features,(bag_index[usable],cluster[usable]),1)
    count=features.sum(axis=1)
    if (count==0).any(): raise ValueError('answer with no cluster membership')
    features/=count[:,None]
    answer_to_bag={b['answer_hash']:b['bag_id'] for b in bags}
    metadata=[None]*len(bags)
    with gzip.open(source_index,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            key=answer_hash(row['sample_id'])
            if key not in answer_to_bag: raise ValueError('source answer absent from blind bag index')
            bid=answer_to_bag[key]
            if bag_index[row['index']]!=bid: raise ValueError('blind bag mapping differs')
            if metadata[bid] is not None: continue
            if row['operation'] not in OPS: raise ValueError('unknown functionality label')
            meta_path=(ROOT/row['metadata_file']).resolve()
            if not meta_path.is_relative_to((ROOT/cfg['capture_directory']/'sequences').resolve()): raise ValueError('invalid metadata path')
            source=json.loads(meta_path.read_text(encoding='utf8'))
            if source['sample_id']!=row['sample_id'] or source['operation']!=row['operation']:
                raise ValueError('source answer label mismatch')
            metadata[bid]={'operation':row['operation'],'source_dataset':str(source['source_dataset']),
                           'task_family':str(row['task_family']),'source_domain':str(row['source_domain']),
                           'step':int(row['step']),'target_token_ids':source['target_token_ids'][:-1]}
    if any(item is None for item in metadata): raise ValueError('a blind bag could not be mapped')
    y=np.asarray([OPS.index(m['operation']) for m in metadata],dtype=np.int64)
    splits=np.asarray([b['split'] for b in bags])
    train=splits=='discovery'; dev=splits=='development'; hold=splits=='holdout'
    if set(y[hold])!=set(range(len(OPS))): raise ValueError('holdout split lacks a functionality class')
    out.mkdir()
    atomic(out/'status.json',{'status':'fitting_answer_level_models'})
    begun=time.monotonic()
    try:
        w,b,tuning,chosen=fit_with_dev(features,y,splits)
        pred=np.argmax(features@w+b,axis=1)
        categorical,columns=categorical_features(metadata,train)
        cw,cb,cat_tuning,cat_l2=fit_with_dev(categorical,y,splits)
        cat_pred=np.argmax(categorical@cw+cb,axis=1)
        text_pred=token_naive_bayes(metadata,y,splits)
        majority=int(np.bincount(y[train],minlength=len(OPS)).argmax())
        majority_pred=np.full_like(y,majority)
        methods={'cluster_histogram_weak_bag':pred,'source_task_domain_step_length_baseline':cat_pred,
                 'answer_token_naive_bayes_baseline':text_pred,'majority_class_baseline':majority_pred}
        results={name:{split:metrics(y[splits==split],guess[splits==split])
                       for split in ['discovery','development','holdout']} for name,guess in methods.items()}
        source_counts=defaultdict(Counter)
        for row in metadata: source_counts[row['source_dataset']][row['operation']]+=1
        task_counts=defaultdict(Counter)
        for row in metadata: task_counts[row['task_family']][row['operation']]+=1
        np.savez(out/'bag_features.npz',cluster_histogram=features,labels=y,
                 split_codes=np.asarray([{'discovery':0,'development':1,'holdout':2}[s] for s in splits],dtype=np.int8))
        np.savez(out/'answer_level_linear_model.npz',weights=w,intercept=b)
        with (out/'answer_predictions.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for i,bag in enumerate(bags):
                row={'bag_id':i,'answer_hash':bag['answer_hash'],'split':bag['split'],'actual_function':OPS[y[i]],
                     'predicted_function':OPS[pred[i]],'source_dataset':metadata[i]['source_dataset'],
                     'task_family':metadata[i]['task_family'],'step':metadata[i]['step'],
                     'cluster_proportions':features[i].tolist()}
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        summary={'status':'complete_exploratory','unit':'answer, with weak supervision on the complete bag',
                 'individual_spans_receive_ground_truth_labels':False,
                 'frozen_cluster_sha256':sha(assignment_path),'cluster_summary_sha256':sha(structure/'summary.json'),
                 'configuration_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
                 'split_counts':dict(Counter(splits.tolist())),'operation_counts_by_split':{
                     split:dict(Counter(metadata[i]['operation'] for i in np.flatnonzero(splits==split)))
                     for split in ['discovery','development','holdout']},
                 'model':'linear answer-level softmax on proportions of eight frozen unlabeled clusters',
                 'hyperparameter_selection':'development macro F1, then development accuracy, then stronger L2',
                 'selected_l2':chosen,'development_tuning':tuning,'metadata_baseline_l2':cat_l2,
                 'metadata_baseline_development_tuning':cat_tuning,'metadata_baseline_columns':columns,
                 'results':results,'source_by_function':{k:dict(v) for k,v in source_counts.items()},
                 'task_by_function':{k:dict(v) for k,v in task_counts.items()},
                 'cross_source_status':'not_evaluated: this SFT gradient capture does not include held-out sources for every function',
                 'limitations':cfg['limitations']+['Cluster proportions use heavily overlapping windows; the independent unit is the answer.',
                    'This linear bag model explains associations with cluster occupancy, not individual span truth.',
                    'Evaluation labels share the same source and model SFT trajectory; not a final unseen test.'],
                 'elapsed_seconds':round(time.monotonic()-begun,2),'finished_utc':datetime.now(timezone.utc).isoformat()}
        atomic(out/'summary.json',summary)
        atomic(out/'status.json',{'status':'complete'})
        print('WEAK_BAG_COMPLETE',json.dumps({'holdout':{name:results[name]['holdout']['accuracy'] for name in methods},
              'split_counts':summary['operation_counts_by_split'],'source_by_function':summary['source_by_function']}),flush=True)
    except BaseException as exc:
        atomic(out/'status.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
