#!/usr/bin/env python3
"""Supervised classification of genuine online-SFT span gradients.

All features are full Q/V LoRA-coordinate directions.  A token Gram matrix is
used only as an exact linear-algebra representation of those coordinates; the
classifier is an ordinary L2-regularized linear softmax model.  Labels belong
to whole answers and are weak labels for their windows.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import bisect
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
from scipy import sparse
import torch
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/supervised_span_gradient_classifier_v0_1.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8',newline='\n') as out:
        json.dump(value,out,ensure_ascii=False,indent=2,allow_nan=False); out.write('\n')
    os.replace(tmp,path)


def read_inputs(cfg):
    capture=ROOT/cfg['capture_directory']; analysis=ROOT/cfg['analysis_directory']
    summary=json.loads((capture/'summary.json').read_text(encoding='utf8'))
    index_summary=json.loads((analysis/'index_summary.json').read_text(encoding='utf8'))
    exact_status=json.loads((analysis/'exact_by_step_v0_2/status.json').read_text(encoding='utf8'))
    coords=json.loads((capture/'parameter_coordinates.json').read_text(encoding='utf8'))
    if summary.get('status')!='complete' or index_summary.get('status')!='indexed' or exact_status.get('status')!='complete':
        raise ValueError('one or more source artifacts are incomplete')
    if coords['selected_count']!=coords['total_trainable_count']:
        raise ValueError('not all trainable LoRA coordinates were captured')
    size=coords['selected_count']
    cursor=0
    for block in coords['coordinates']:
        if block['start']!=cursor or block['end']<=cursor or np.prod(block['shape'])!=block['end']-cursor:
            raise ValueError('invalid coordinate layout')
        cursor=block['end']
    if cursor!=size: raise ValueError('coordinate layout is incomplete')
    entries={}
    for path in sorted((capture/'sequences').glob('*/metadata.json')):
        meta=json.loads(path.read_text(encoding='utf8'))
        if meta.get('status')!='complete_sequence' or meta['operation'] not in cfg['operations']:
            raise ValueError('invalid sequence metadata '+str(path))
        sid=meta['sample_id']
        if sid in entries: raise ValueError('duplicate sample ID')
        if meta['analysis_partition'] not in ('discovery','holdout'):
            raise ValueError('invalid discovery/holdout partition')
        if len(meta['target_token_ids'])!=meta['target_tokens'] or meta['target_tokens']<=15:
            raise ValueError('invalid target tokens')
        entries[sid]={'meta':meta,'gradient_file':path.parent/'token_gradients.npy','records':[]}
    if len(entries)!=summary['completed_sequences']: raise ValueError('sample count differs from capture')
    norms=np.load(analysis/'exact_by_step_v0_2/window_norms.npy',mmap_mode='r',allow_pickle=False)
    if norms.shape!=(index_summary['span_count'],) or norms.dtype!=np.float64:
        raise ValueError('invalid original-space window norm array')
    with gzip.open(analysis/'span_index.jsonl.gz','rt',encoding='utf8') as stream:
        count=0
        for line in stream:
            rec=json.loads(line)
            if rec['index']!=count or not 5<=rec['length']<=15 or rec['end']-rec['start']!=rec['length']:
                raise ValueError('invalid window index')
            entry=entries.get(rec['sample_id'])
            if entry is None: raise ValueError('unknown sample ID')
            meta=entry['meta']
            if (rec['step']!=meta['step'] or rec['operation']!=meta['operation'] or
                    rec['group']!=meta['pair_id'] or rec['analysis_partition']!=meta['analysis_partition'] or
                    rec['start']<0 or rec['end']>meta['target_tokens']-1):
                raise ValueError('index and metadata disagree')
            entry['records'].append(rec)
            count+=1
    if count!=index_summary['span_count']: raise ValueError('window index count differs')
    by_step=defaultdict(list)
    seen_groups=set()
    for sid,entry in entries.items():
        meta=entry['meta']; n=meta['target_tokens']-1
        expected=sum(max(0,n-width+1) for width in range(5,16))
        if len(entry['records'])!=expected: raise ValueError('missing window for '+sid)
        if meta['pair_id'] in seen_groups: raise ValueError('context group reused across samples')
        seen_groups.add(meta['pair_id'])
        entry['sample_id']=sid
        by_step[meta['step']].append(entry)
    if len(by_step)!=cfg['steps']: raise ValueError('unexpected number of steps')
    for step,items in by_step.items():
        if len(items)!=cfg['expected_samples_per_step']: raise ValueError('unexpected step sample count')
        counts=Counter((e['meta']['operation'],e['meta']['analysis_partition']) for e in items)
        if any(counts[(op,part)]!=n for op in cfg['operations'] for part,n in [('discovery',6),('holdout',2)]):
            raise ValueError('unexpected grouped split')
    return capture,analysis,coords,norms,dict(by_step)


def make_gram(entries,size,cfg,progress):
    offsets=[]; total=0
    for entry in entries:
        n=entry['meta']['target_tokens']-1
        offsets.append(total); entry['offset']=total; entry['n']=n; total+=n
    if total*size*4 > 17*1024**3:
        raise RuntimeError('per-step host-memory estimate exceeds 17 GiB')
    free,_=torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib']*1024**3: raise RuntimeError('insufficient free GPU memory')
    host=np.empty((total,size),dtype=np.float32)
    for entry in entries:
        raw=np.load(entry['gradient_file'],mmap_mode='r',allow_pickle=False)
        if raw.shape!=(entry['meta']['target_tokens'],size) or raw.dtype!=np.float32:
            raise ValueError('unexpected source gradient array')
        lo=entry['offset']; host[lo:lo+entry['n']]=raw[:-1]
        if not np.isfinite(host[lo:lo+entry['n']]).all(): raise ValueError('nonfinite source gradient')
    gram=torch.zeros((total,total),dtype=torch.float64,device='cuda')
    chunk=cfg['coordinate_chunk_size']
    for start in range(0,size,chunk):
        block_np=np.ascontiguousarray(host[:,start:min(size,start+chunk)])
        block=torch.from_numpy(block_np).to(device='cuda',dtype=torch.float64)
        gram.addmm_(block,block.T)
        del block,block_np
        if (start//chunk+1)%8==0:
            progress('gram',{'completed_coordinate_blocks':start//chunk+1,
                             'total_coordinate_blocks':math.ceil(size/chunk)})
    token_norm=torch.sqrt(torch.clamp(torch.diagonal(gram),min=0))
    token_norm_np=token_norm.cpu().numpy()
    nonzero=token_norm>0
    inv=torch.where(nonzero,1/token_norm,0)
    gram.mul_(inv[:,None]); gram.mul_(inv[None,:])
    kernel=gram.cpu().numpy()
    if not np.isfinite(kernel).all() or np.max(np.abs(kernel))>1.0001:
        raise ValueError('invalid normalized token Gram matrix')
    del gram,token_norm,inv,nonzero
    torch.cuda.empty_cache()
    return host,kernel,token_norm_np


def build_features(entries,kernel,token_norm,norms,cfg):
    indices=[]; values=[]; indptr=[0]; labels=[]; sample_ids=[]; starts=[]; window_ids=[]
    check_errors=[]; invalid=0
    for si,entry in enumerate(entries):
        entry['row_start']=len(labels)
        records=entry['records']
        for ci in [0,len(records)//2,len(records)-1]:
            rec=records[ci]; a=entry['offset']+rec['start']; b=entry['offset']+rec['end']
            raw=kernel[a:b,a:b]*np.outer(token_norm[a:b],token_norm[a:b])
            result=math.sqrt(max(0,float(np.sum(raw,dtype=np.float64))))
            expected=float(norms[rec['index']])
            if expected>cfg['min_direction_norm']:
                error=abs(result-expected)/expected; check_errors.append(error)
                if error>cfg['max_gram_norm_relative_error']:
                    raise ValueError('original Gram window norm differs: '+str(error))
        for rec in records:
            norm=float(norms[rec['index']])
            if not math.isfinite(norm): raise ValueError('nonfinite window norm')
            if norm<=cfg['min_direction_norm']:
                invalid+=1; continue
            a=entry['offset']+rec['start']; b=entry['offset']+rec['end']
            indices.extend(range(a,b)); values.extend((token_norm[a:b]/norm).tolist())
            indptr.append(len(indices)); labels.append(cfg['operations'].index(entry['meta']['operation']))
            sample_ids.append(si); starts.append(rec['start']); window_ids.append(rec['index'])
        entry['row_end']=len(labels)
        if entry['row_end']==entry['row_start']: raise ValueError('answer has no nonzero window')
    features=sparse.csr_matrix((np.asarray(values,dtype=np.float64),np.asarray(indices,dtype=np.int32),
                                np.asarray(indptr,dtype=np.int64)),shape=(len(labels),len(token_norm)))
    return features,np.asarray(labels,dtype=np.int32),np.asarray(sample_ids,dtype=np.int32),\
           np.asarray(starts,dtype=np.int32),np.asarray(window_ids,dtype=np.int64),check_errors,invalid


def validate_cosines(host,entries,kernel,token_norm,norms,cfg):
    errors=[]
    for i in range(0,min(16,len(entries)),2):
        a,b=entries[i],entries[i+1]
        ar=a['records'][len(a['records'])//2]; br=b['records'][len(b['records'])//2]
        a0=a['offset']+ar['start']; a1=a['offset']+ar['end']
        b0=b['offset']+br['start']; b1=b['offset']+br['end']
        av=np.sum(host[a0:a1],axis=0,dtype=np.float64)
        bv=np.sum(host[b0:b1],axis=0,dtype=np.float64)
        denom=float(np.linalg.norm(av)*np.linalg.norm(bv))
        if denom<=cfg['min_direction_norm']: continue
        direct=float(np.dot(av,bv)/denom)
        na=float(norms[ar['index']]); nb=float(norms[br['index']])
        local=kernel[a0:a1,b0:b1]*np.outer(token_norm[a0:a1],token_norm[b0:b1])
        approximate=float(np.sum(local,dtype=np.float64)/(na*nb))
        error=abs(direct-approximate); errors.append(error)
        if error>cfg['max_gram_direct_cosine_absolute_error']:
            raise ValueError('original Gram cosine differs from direct gradient sum: '+str(error))
    return errors


def softmax(logits):
    e=np.exp(logits-np.max(logits,axis=1,keepdims=True))
    return e/np.sum(e,axis=1,keepdims=True)


def fit(features,kernel,labels,sample_ids,train_mask,cfg):
    x=features[train_mask]
    y=labels[train_mask]
    members=sample_ids[train_mask]
    unique,counts=np.unique(members,return_counts=True)
    count_map=dict(zip(unique.tolist(),counts.tolist()))
    weights=np.asarray([1/(len(unique)*count_map[int(i)]) for i in members],dtype=np.float64)
    if abs(float(weights.sum())-1)>1e-9: raise ValueError('classifier sample averaging mismatch')
    q=np.zeros((kernel.shape[0],len(cfg['operations'])),dtype=np.float64)
    bias=np.zeros(len(cfg['operations']),dtype=np.float64)
    history=[]; lr=cfg['learning_rate']; reg=cfg['classifier_l2']
    for epoch in range(cfg['iterations']):
        scores=x@(kernel@q)+bias
        probabilities=softmax(scores)
        if epoch==0 or (epoch+1)%50==0:
            ce=-float(np.sum(weights*np.log(np.maximum(probabilities[np.arange(len(y)),y],1e-300))))
            objective=ce+0.5*reg*float(np.sum(q*(kernel@q)))
            history.append({'iteration':epoch+1,'cross_entropy':ce,'objective':objective})
        errors=probabilities.copy(); errors[np.arange(len(y)),y]-=1
        errors*=weights[:,None]
        q=(1-lr*reg)*q-lr*(x.T@errors)
        bias-=lr*np.sum(errors,axis=0)
        if not np.isfinite(q).all() or not np.isfinite(bias).all(): raise ValueError('nonfinite classifier parameters')
    return q,bias,history


def get_predictions(features,kernel,q,bias,entries,labels,sample_ids,starts,start_min=0):
    scores=np.asarray(features@(kernel@q))+bias
    rows=[]
    for i,entry in enumerate(entries):
        mask=(sample_ids==i)&(starts>=start_min)
        if not mask.any(): raise ValueError('answer has no windows in evaluation condition')
        mean_scores=np.mean(scores[mask],axis=0)
        rows.append({'sample_id':entry['sample_id'],'step':entry['meta']['step'],
                     'partition':entry['meta']['analysis_partition'],'source_domain':entry['meta']['source_domain'],
                     'truth':int(labels[mask][0]),'predicted':int(np.argmax(mean_scores)),
                     'mean_logits':[float(v) for v in mean_scores],
                     'window_count':int(mask.sum()),'window_correct':int(np.sum(np.argmax(scores[mask],axis=1)==labels[mask]))})
    return rows,scores


def evaluate(rows,partition,operations):
    matrix=np.zeros((len(operations),len(operations)),dtype=np.int64)
    chosen=[r for r in rows if r['partition']==partition]
    for row in chosen: matrix[row['truth'],row['predicted']]+=1
    total=int(matrix.sum()); correct=int(np.trace(matrix))
    by_class={}
    for k,op in enumerate(operations):
        tp=int(matrix[k,k]); actual=int(matrix[k,:].sum()); predicted=int(matrix[:,k].sum())
        fp=predicted-tp; tn=total-actual-fp
        by_class[op]={'actual_answers':actual,'correct':tp,'recall':tp/actual if actual else None,
                      'false_negative_rate':(actual-tp)/actual if actual else None,
                      'precision':tp/predicted if predicted else None,
                      'false_positive_rate':fp/(fp+tn) if fp+tn else None}
    return {'answers':total,'correct':correct,'accuracy':correct/total if total else None,
            'error_rate':(total-correct)/total if total else None,
            'confusion_rows_true_columns_predicted':matrix.tolist(),'class_metrics':by_class,
            'windows':sum(r.get('window_count',0) for r in chosen),
            'correct_windows':sum(r.get('window_correct',0) for r in chosen)}


def text_only_predictions(entries,operations):
    """Answer-token multinomial Naive Bayes, for shortcut diagnosis."""
    counts=[Counter() for _ in operations]; totals=Counter(); classes=Counter(); vocabulary=set()
    for entry in entries:
        meta=entry['meta']
        if meta['analysis_partition']!='discovery': continue
        y=operations.index(meta['operation']); ids=meta['target_token_ids'][:-1]
        counts[y].update(ids); totals[y]+=len(ids); classes[y]+=1; vocabulary.update(ids)
    size=len(vocabulary)+1; nclasses=sum(classes.values()); rows=[]
    for entry in entries:
        meta=entry['meta']; bag=Counter(meta['target_token_ids'][:-1]); scores=[]
        for k in range(len(operations)):
            prior=math.log((classes[k]+1)/(nclasses+len(operations)))
            denom=math.log(totals[k]+size)
            scores.append(prior+sum(freq*(math.log(counts[k][token]+1)-denom) for token,freq in bag.items()))
        rows.append({'sample_id':entry['sample_id'],'step':meta['step'],'partition':meta['analysis_partition'],
                     'truth':operations.index(meta['operation']),'predicted':int(np.argmax(scores))})
    return rows


def recover_weights_and_means(host,token_norm,q,features,entries,size,cfg):
    held=[i for i,e in enumerate(entries) if e['meta']['analysis_partition']=='holdout']
    means=[]
    for i in held:
        e=entries[i]
        means.append(np.asarray(features[e['row_start']:e['row_end']].mean(axis=0)).ravel())
    coefficients=np.column_stack([q,np.asarray(means).T])
    coefficients=np.divide(coefficients,token_norm[:,None],out=np.zeros_like(coefficients),where=token_norm[:,None]>0)
    coeff=torch.as_tensor(coefficients.T,dtype=torch.float64,device='cuda')
    result=np.empty((coefficients.shape[1],size),dtype=np.float32)
    chunk=cfg['coordinate_chunk_size']
    for start in range(0,size,chunk):
        block_np=np.ascontiguousarray(host[:,start:min(size,start+chunk)])
        block=torch.from_numpy(block_np).to(device='cuda',dtype=torch.float64)
        result[:,start:start+block.shape[1]]=(coeff@block).float().cpu().numpy()
        del block,block_np
    del coeff
    if not np.isfinite(result).all(): raise ValueError('nonfinite recovered coordinate weights')
    return result[:len(cfg['operations'])],result[len(cfg['operations']):],held


def explain(weights,means,held,entries,rows,bias,coords,cfg):
    blocks=coords['coordinates']; ends=[b['end'] for b in blocks]
    explanations=[]; layer_sensitivity=[]
    for k,op in enumerate(cfg['operations']):
        contrast=weights[k].astype(np.float64)-np.mean(np.delete(weights,k,axis=0),axis=0,dtype=np.float64)
        total=float(contrast@contrast)
        by_layer=defaultdict(float)
        for block in blocks:
            match=re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.',block['name'])
            if not match: raise ValueError('unexpected LoRA parameter name')
            v=contrast[block['start']:block['end']]
            by_layer[int(match.group(1))]+=float(v@v)
        for layer,value in sorted(by_layer.items()):
            layer_sensitivity.append({'operation':op,'layer':layer,'fraction_of_squared_contrast_weight':value/total if total else None})
    for position,i in enumerate(held):
        row=rows[i]; entry=entries[i]; x=means[position].astype(np.float64)
        direct=weights.astype(np.float64)@x+bias
        error=float(np.max(np.abs(direct-np.asarray(row['mean_logits']))))
        if error>cfg['max_direct_score_absolute_error']:
            raise ValueError('recovered classifier score differs from Gram model: '+str(error))
        pred=row['predicted']; truth=row['truth']
        competitor=truth if pred!=truth else int(np.argsort(-direct)[1])
        product=(weights[pred].astype(np.float64)-weights[competitor].astype(np.float64))*x
        by_layer=defaultdict(float)
        for block in blocks:
            match=re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.',block['name'])
            by_layer[int(match.group(1))]+=float(np.sum(product[block['start']:block['end']],dtype=np.float64))
        top=np.argpartition(np.abs(product),-20)[-20:]
        top=top[np.argsort(-np.abs(product[top]))]
        positions=[]
        for flat in top:
            block=blocks[bisect.bisect_right(ends,int(flat))]
            positions.append({'parameter_name':block['name'],
                'position':[int(v) for v in np.unravel_index(int(flat)-block['start'],block['shape'])],
                'signed_score_contribution':float(product[flat])})
        explanations.append({'sample_id':entry['sample_id'],'step':entry['meta']['step'],
            'truth':cfg['operations'][truth],'predicted':cfg['operations'][pred],
            'compared_against':cfg['operations'][competitor],
            'margin':float(direct[pred]-direct[competitor]),'bias_difference':float(bias[pred]-bias[competitor]),
            'sum_parameter_contributions':float(np.sum(product,dtype=np.float64)),
            'layer_signed_contributions':dict(sorted(by_layer.items())),
            'largest_absolute_coordinate_contributions':positions,'recovered_logit_max_absolute_error':error})
    return explanations,layer_sensitivity


def explain_holdout_windows(host,weights,entries,held,scores,sample_ids,window_ids,norms,bias,coords,cfg,tokenizer):
    """Inspect a correct and an incorrect high-margin span when each exists."""
    blocks=coords['coordinates']; ends=[b['end'] for b in blocks]; explanations=[]
    for i in held:
        entry=entries[i]; truth=cfg['operations'].index(entry['meta']['operation'])
        candidates=np.flatnonzero(sample_ids==i)
        if not len(candidates): continue
        logits=scores[candidates]
        rankings=np.argsort(-logits,axis=1)
        predictions=rankings[:,0]
        margins=logits[np.arange(len(candidates)),rankings[:,0]]-logits[np.arange(len(candidates)),rankings[:,1]]
        for kind,mask in [('correct_weak_label',predictions==truth),('incorrect_weak_label',predictions!=truth)]:
            loc=np.flatnonzero(mask)
            if not len(loc): continue
            local=int(loc[np.argmax(margins[loc])]); row_index=int(candidates[local])
            index=int(window_ids[row_index]); rec=next(r for r in entry['records'] if r['index']==index)
            start=entry['offset']+rec['start']; end=entry['offset']+rec['end']
            vec=np.sum(host[start:end],axis=0,dtype=np.float64)/float(norms[index])
            direct=weights.astype(np.float64)@vec+bias
            error=float(np.max(np.abs(direct-scores[row_index])))
            if error>cfg['max_direct_score_absolute_error']:
                raise ValueError('recovered window logits differ: '+str(error))
            pred=int(predictions[local]); competitor=truth if pred!=truth else int(rankings[local,1])
            product=(weights[pred].astype(np.float64)-weights[competitor].astype(np.float64))*vec
            by_layer=defaultdict(float)
            for block in blocks:
                match=re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.',block['name'])
                by_layer[int(match.group(1))]+=float(np.sum(product[block['start']:block['end']],dtype=np.float64))
            top=np.argpartition(np.abs(product),-20)[-20:]
            top=top[np.argsort(-np.abs(product[top]))]
            coordinates=[]
            for flat in top:
                block=blocks[bisect.bisect_right(ends,int(flat))]
                coordinates.append({'parameter_name':block['name'],
                    'position':[int(v) for v in np.unravel_index(int(flat)-block['start'],block['shape'])],
                    'signed_score_contribution':float(product[flat])})
            explanations.append({'sample_id':entry['sample_id'],'step':entry['meta']['step'],'window_index':index,
                'start':rec['start'],'end':rec['end'],'length':rec['length'],'case':kind,
                'text':tokenizer.decode(entry['meta']['target_token_ids'][rec['start']:rec['end']],skip_special_tokens=False),
                'whole_answer_weak_label':cfg['operations'][truth],'predicted':cfg['operations'][pred],
                'compared_against':cfg['operations'][competitor],
                'margin':float(direct[pred]-direct[competitor]),'bias_difference':float(bias[pred]-bias[competitor]),
                'sum_parameter_contributions':float(np.sum(product,dtype=np.float64)),
                'layer_signed_contributions':dict(sorted(by_layer.items())),
                'largest_absolute_coordinate_contributions':coordinates,'recovered_logit_max_absolute_error':error})
    return explanations


def aggregate(steps,key,operations):
    rows=[row for step in steps for row in step[key]]
    return evaluate(rows,'holdout',operations)


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    dest=ROOT/cfg['output_directory']
    if dest.exists(): raise FileExistsError('refusing to overwrite '+str(dest))
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction']>0.45:
        raise RuntimeError('CUDA unavailable or configured memory fraction exceeds agreed limit')
    if shutil.disk_usage(dest.parent).free<cfg['disk_min_remaining_gib']*1024**3:
        raise RuntimeError('disk reserve not available')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    started=time.monotonic()
    capture,analysis,coords,norms,by_step=read_inputs(cfg)
    dest.mkdir(parents=True)
    status=dest/'status.json'
    state={'status':'running','phase':'initializing','completed_steps':0,'total_steps':cfg['steps']}
    def progress(phase,extra=None):
        state.update({'status':'running','phase':phase,'elapsed_seconds':round(time.monotonic()-started,1),
                      'disk_free_gib':round(shutil.disk_usage(dest).free/1024**3,2),
                      'updated_utc':datetime.now(timezone.utc).isoformat()})
        if extra: state.update(extra)
        write_json(status,state)
        print('CLASSIFIER_PROGRESS',json.dumps(state,ensure_ascii=False),flush=True)
    progress('initializing')
    try:
        write_json(dest/'provenance.json',{'config':cfg,'config_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
            'capture_summary_sha256':sha(capture/'summary.json'),'index_summary_sha256':sha(analysis/'index_summary.json'),
            'coordinate_sha256':sha(capture/'parameter_coordinates.json'),
            'exact_norm_array_sha256':sha(analysis/'exact_by_step_v0_2/window_norms.npy')})
        completed=[]; all_explanations=[]; all_window_explanations=[]; all_layers=[]
        tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg['model_directory'],local_files_only=True)
        for step in sorted(by_step):
            if shutil.disk_usage(dest).free<cfg['disk_min_remaining_gib']*1024**3:
                raise RuntimeError('disk reserve reached')
            entries=sorted(by_step[step],key=lambda e:e['sample_id'])
            state['current_step']=step
            stepdir=dest/f'step_{step:04d}.partial'
            stepdir.mkdir()
            progress('load_and_gram',{'current_step':step})
            host,kernel,token_norm=make_gram(entries,coords['selected_count'],cfg,progress)
            features,labels,sample_ids,starts,window_ids,norm_errors,invalid=build_features(entries,kernel,token_norm,norms,cfg)
            cosine_errors=validate_cosines(host,entries,kernel,token_norm,norms,cfg)
            parts=np.asarray([e['meta']['analysis_partition'] for e in entries])
            train=(parts[sample_ids]=='discovery'); hold=(parts[sample_ids]=='holdout')
            if not train.any() or not hold.any(): raise ValueError('empty training or holdout windows')
            progress('fit_classifier',{'current_step':step,'valid_windows':len(labels),'invalid_windows':invalid})
            q,bias,history=fit(features,kernel,labels,sample_ids,train,cfg)
            rows,scores=get_predictions(features,kernel,q,bias,entries,labels,sample_ids,starts)
            ablate=train&(starts>=cfg['ablated_start_tokens'])
            aq,ab,ahistory=fit(features,kernel,labels,sample_ids,ablate,cfg)
            arows,_=get_predictions(features,kernel,aq,ab,entries,labels,sample_ids,starts,cfg['ablated_start_tokens'])
            del aq,ab
            discovery_ids=np.flatnonzero(parts=='discovery')
            shuffled_by_sample={int(i):int(cfg['operations'].index(entries[i]['meta']['operation'])) for i in discovery_ids}
            order=np.random.default_rng(cfg['shuffle_seed']+step).permutation(discovery_ids)
            permuted={int(target):shuffled_by_sample[int(source)] for target,source in zip(discovery_ids,order)}
            shuffled_labels=labels.copy()
            for i,label in permuted.items(): shuffled_labels[sample_ids==i]=label
            sq,sb,shistory=fit(features,kernel,shuffled_labels,sample_ids,train,cfg)
            srows,_=get_predictions(features,kernel,sq,sb,entries,labels,sample_ids,starts)
            del sq,sb,shuffled_labels
            text_rows=text_only_predictions(entries,cfg['operations'])
            progress('recover_original_coordinate_weights',{'current_step':step})
            weights,means,held=recover_weights_and_means(host,token_norm,q,features,entries,coords['selected_count'],cfg)
            np.save(stepdir/'classifier_weights.npy',weights)
            np.save(stepdir/'classifier_bias.npy',bias)
            explanations,layers=explain(weights,means,held,entries,rows,bias,coords,cfg)
            window_explanations=explain_holdout_windows(host,weights,entries,held,scores,sample_ids,
                                                        window_ids,norms,bias,coords,cfg,tokenizer)
            for item in layers: item['step']=step
            all_explanations.extend(explanations); all_window_explanations.extend(window_explanations); all_layers.extend(layers)
            window_predictions=np.argmax(scores,axis=1)
            window_matrix=np.zeros((len(cfg['operations']),len(cfg['operations'])),dtype=np.int64)
            np.add.at(window_matrix,(labels[hold],window_predictions[hold]),1)
            with gzip.open(stepdir/'window_predictions.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
                for j in range(len(labels)):
                    entry=entries[int(sample_ids[j])]
                    row={'index':int(window_ids[j]),'sample_id':entry['sample_id'],
                         'partition':entry['meta']['analysis_partition'],
                         'whole_answer_weak_label':cfg['operations'][int(labels[j])],
                         'predicted':cfg['operations'][int(window_predictions[j])],
                         'logits':[float(v) for v in scores[j]]}
                    out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
            result={'step':step,'status':'complete','valid_windows':len(labels),'zero_norm_windows':invalid,
                'models':{'all_spans':{'discovery':evaluate(rows,'discovery',cfg['operations']),
                                      'holdout':evaluate(rows,'holdout',cfg['operations']),'training_history':history},
                          'after_first_10':{'holdout':evaluate(arows,'holdout',cfg['operations']),'training_history':ahistory},
                          'shuffled_training_labels':{'holdout':evaluate(srows,'holdout',cfg['operations']),'training_history':shistory},
                          'answer_text_naive_bayes':{'holdout':evaluate(text_rows,'holdout',cfg['operations'])}},
                'holdout_window_confusion_rows_weak_label_columns_predicted':window_matrix.tolist(),
                'numerical_checks':{'gram_norm_checks':len(norm_errors),'max_norm_relative_error':max(norm_errors) if norm_errors else None,
                                    'gram_direct_cosine_checks':len(cosine_errors),'max_cosine_absolute_error':max(cosine_errors) if cosine_errors else None,
                                    'max_recovered_logit_error':max(x['recovered_logit_max_absolute_error'] for x in explanations)}}
            write_json(stepdir/'summary.json',result)
            for filename,items in [('predictions.jsonl',rows),('predictions_after_first_10.jsonl',arows),
                                   ('predictions_label_shuffle.jsonl',srows),('predictions_text_only.jsonl',text_rows),
                                   ('holdout_decision_explanations.jsonl',explanations),
                                   ('holdout_window_explanations.jsonl',window_explanations)]:
                with (stepdir/filename).open('x',encoding='utf8',newline='\n') as out:
                    for row in items: out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            os.replace(stepdir,dest/f'step_{step:04d}')
            completed.append({'step':step,'rows':rows,'ablation_rows':arows,'shuffle_rows':srows,
                              'text_rows':text_rows,'summary':result})
            state['completed_steps']=step
            progress('step_complete',{'current_step':step,'holdout':result['models']['all_spans']['holdout']})
            del host,kernel,token_norm,features,labels,sample_ids,starts,window_ids,weights,means,q,bias,scores
            gc.collect(); torch.cuda.empty_cache()
        with (dest/'holdout_decision_explanations.jsonl').open('x',encoding='utf8',newline='\n') as out:
            for row in all_explanations: out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        with (dest/'holdout_window_explanations.jsonl').open('x',encoding='utf8',newline='\n') as out:
            for row in all_window_explanations: out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        with (dest/'layer_sensitivity.jsonl').open('x',encoding='utf8',newline='\n') as out:
            for row in all_layers: out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        summary={'status':'complete','steps':len(completed),'operations':cfg['operations'],
            'all_spans_holdout':aggregate(completed,'rows',cfg['operations']),
            'after_first_10_holdout':aggregate(completed,'ablation_rows',cfg['operations']),
            'shuffled_training_labels_holdout':aggregate(completed,'shuffle_rows',cfg['operations']),
            'answer_text_naive_bayes_holdout':aggregate(completed,'text_rows',cfg['operations']),
            'step_summaries':[x['summary'] for x in completed],
            'elapsed_seconds':round(time.monotonic()-started,1),'peak_gpu_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),
            'limitations':cfg['limitations'],'finished_utc':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'summary.json',summary)
        write_json(status,{'status':'complete','completed_steps':len(completed),'total_steps':cfg['steps'],
                           'elapsed_seconds':summary['elapsed_seconds']})
        print('CLASSIFIER_COMPLETE',json.dumps({k:summary[k] for k in ['status','steps','all_spans_holdout',
              'after_first_10_holdout','shuffled_training_labels_holdout','answer_text_naive_bayes_holdout']},ensure_ascii=False),flush=True)
    except BaseException as exc:
        write_json(status,{'status':'failed_or_interrupted','completed_steps':len(locals().get('completed',[])),
            'current_step':state.get('current_step'),'exception_type':type(exc).__name__,
            'message':str(exc),'traceback':traceback.format_exc(),'elapsed_seconds':round(time.monotonic()-started,1)})
        raise


if __name__=='__main__': main()
