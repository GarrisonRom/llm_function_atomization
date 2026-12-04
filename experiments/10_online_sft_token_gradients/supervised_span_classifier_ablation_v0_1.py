#!/usr/bin/env python3
"""Ablate trained classifier feature coordinates on held-out span gradients.

Selection uses only the previously fitted classifier weights.  We remove a
layer or coordinates from the classifier's score calculation, without changing
the language model or retraining either model.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import bisect,gc,gzip,json,math,os,re,shutil,time,traceback
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/supervised_span_gradient_classifier_v0_1.json'


def write_json(path,value):
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with temp.open('x',encoding='utf8') as out:
        json.dump(value,out,ensure_ascii=False,indent=2,allow_nan=False); out.write('\n')
    os.replace(temp,path)


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    capture=ROOT/cfg['capture_directory']; analysis=ROOT/cfg['analysis_directory']
    classifier=ROOT/cfg['output_directory']
    dest=ROOT/'outputs/experiments/research_reset_v0_1/supervised_span_classifier_feature_ablation_v0_1'
    if dest.exists(): raise FileExistsError('refusing to overwrite '+str(dest))
    completed=json.loads((classifier/'summary.json').read_text(encoding='utf8'))
    if completed['status']!='complete': raise ValueError('classifier is incomplete')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<cfg['gpu_min_free_gib']*1024**3:
        raise RuntimeError('insufficient free GPU memory')
    if shutil.disk_usage(dest.parent).free<cfg['disk_min_remaining_gib']*1024**3:
        raise RuntimeError('insufficient disk reserve')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    coords=json.loads((capture/'parameter_coordinates.json').read_text(encoding='utf8'))
    size=coords['selected_count']; blocks=coords['coordinates']; ends=[b['end'] for b in blocks]
    norms=np.load(analysis/'exact_by_step_v0_2/window_norms.npy',mmap_mode='r',allow_pickle=False)
    entries={}
    for path in sorted((capture/'sequences').glob('*/metadata.json')):
        meta=json.loads(path.read_text(encoding='utf8'))
        if meta['analysis_partition']=='holdout':
            entries[meta['sample_id']]={'meta':meta,'gradient_file':path.parent/'token_gradients.npy','records':[]}
    with gzip.open(analysis/'span_index.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            rec=json.loads(line)
            if rec['sample_id'] in entries: entries[rec['sample_id']]['records'].append(rec)
    if len(entries)!=64: raise ValueError('unexpected holdout count')
    dest.mkdir(parents=True)
    status=dest/'status.json'; start=time.monotonic(); results=[]; selections=[]
    try:
        for step in range(1,9):
            write_json(status,{'status':'running','step':step,'completed_steps':step-1,'elapsed_seconds':round(time.monotonic()-start,1)})
            stepdir=classifier/f'step_{step:04d}'
            weights=np.load(stepdir/'classifier_weights.npy',allow_pickle=False).astype(np.float64)
            bias=np.load(stepdir/'classifier_bias.npy',allow_pickle=False).astype(np.float64)
            if weights.shape!=(4,size) or bias.shape!=(4,): raise ValueError('unexpected classifier shape')
            contrast=weights-weights.mean(axis=0,keepdims=True)
            importance=np.sum(contrast*contrast,axis=0)
            by_layer=defaultdict(float); layer_indices=defaultdict(list)
            for block in blocks:
                match=re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.',block['name'])
                if not match: raise ValueError('unknown parameter block')
                layer=int(match.group(1)); a,b=block['start'],block['end']
                by_layer[layer]+=float(importance[a:b].sum())
                layer_indices[layer].append((a,b))
            top_layer=max(by_layer,key=by_layer.get)
            layer_ids=np.concatenate([np.arange(a,b,dtype=np.int64) for a,b in layer_indices[top_layer]])
            top=np.argpartition(importance,-100)[-100:]; top.sort()
            # One deterministic random set matched to the same parameter tensors.
            random=np.random.default_rng(20261120+step); random_ids=[]
            for block in blocks:
                selected=top[(top>=block['start'])&(top<block['end'])]
                if not len(selected): continue
                pool=np.setdiff1d(np.arange(block['start'],block['end'],dtype=np.int64),selected,assume_unique=True)
                random_ids.extend(random.choice(pool,size=len(selected),replace=False).tolist())
            random_ids=np.asarray(sorted(random_ids),dtype=np.int64)
            if len(random_ids)!=100 or set(random_ids)&set(top.tolist()): raise ValueError('invalid matched random coordinates')
            chosen=[]
            for flat in top:
                block=blocks[bisect.bisect_right(ends,int(flat))]
                chosen.append({'parameter_name':block['name'],'position':[int(v) for v in np.unravel_index(int(flat)-block['start'],block['shape'])]})
            selections.append({'step':step,'highest_weight_energy_layer':top_layer,'top100_training_weight_coordinates':chosen,
                               'selection_uses':'trained classifier weights only; no holdout labels'})
            predictions={r['sample_id']:r for r in (json.loads(x) for x in (stepdir/'predictions.jsonl').read_text(encoding='utf8').splitlines()) if r['partition']=='holdout'}
            samples=sorted((e for e in entries.values() if e['meta']['step']==step),key=lambda e:e['meta']['sample_id'])
            if len(samples)!=8 or set(predictions)!={e['meta']['sample_id'] for e in samples}:
                raise ValueError('holdout predictions do not match source')
            for e in samples:
                meta=e['meta']; valid=[r for r in e['records'] if float(norms[r['index']])>cfg['min_direction_norm']]
                if not valid: raise ValueError('no valid spans')
                coeff=np.zeros(meta['target_tokens']-1,dtype=np.float64)
                for r in valid: coeff[r['start']:r['end']]+=1/float(norms[r['index']])/len(valid)
                source=np.load(e['gradient_file'],mmap_mode='r',allow_pickle=False)
                if source.shape!=(meta['target_tokens'],size): raise ValueError('gradient shape mismatch')
                host=np.array(source[:-1],dtype=np.float32,copy=True)
                cv=torch.as_tensor(coeff[None,:],dtype=torch.float64,device='cuda')
                vec=np.empty(size,dtype=np.float64)
                for offset in range(0,size,cfg['coordinate_chunk_size']):
                    piece=np.ascontiguousarray(host[:,offset:offset+cfg['coordinate_chunk_size']])
                    tensor=torch.from_numpy(piece).to(device='cuda',dtype=torch.float64)
                    vec[offset:offset+tensor.shape[1]]=(cv@tensor).cpu().numpy()[0]
                    del piece,tensor
                del cv,host
                full=weights@vec+bias
                expected=np.asarray(predictions[meta['sample_id']]['mean_logits'])
                error=float(np.max(np.abs(full-expected)))
                if error>cfg['max_direct_score_absolute_error']: raise ValueError('classifier score reconstruction differs '+str(error))
                def predict_after_removal(ids): return int(np.argmax(full-weights[:,ids]@vec[ids]))
                results.append({'step':step,'sample_id':meta['sample_id'],'truth':cfg['operations'].index(meta['operation']),
                    'predicted':int(np.argmax(full)),'remove_highest_weight_layer':predict_after_removal(layer_ids),
                    'remove_top100_coordinates':predict_after_removal(top),
                    'remove_matched_random100_coordinates':predict_after_removal(random_ids),
                    'selected_layer':top_layer,'max_reconstruction_error':error})
                print('FEATURE_ABLATION_SAMPLE',step,len([r for r in results if r['step']==step]),'/8',flush=True)
                torch.cuda.empty_cache()
            del weights,bias,contrast,importance
            gc.collect()
        with (dest/'per_sample.jsonl').open('x',encoding='utf8',newline='\n') as out:
            for row in results: out.write(json.dumps(row,ensure_ascii=False)+'\n')
        write_json(dest/'selected_training_coordinates.json',{'items':selections})
        metrics={}
        for key in ['predicted','remove_highest_weight_layer','remove_top100_coordinates','remove_matched_random100_coordinates']:
            correct=sum(r[key]==r['truth'] for r in results)
            changed=sum(r[key]!=r['predicted'] for r in results)
            metrics[key]={'answers':len(results),'correct':correct,'accuracy':correct/len(results),
                          'prediction_changed':changed}
        report={'status':'complete','metrics':metrics,'steps':8,'highest_weight_energy_layers':[s['highest_weight_energy_layer'] for s in selections],
            'definition':'zero the indicated original-coordinate classifier contribution in held-out answer mean logits; features are not renormalized',
            'limitations':['Selected weights explain this classifier and cannot be interpreted as a causal location of a general LLM capability.',
                'Top layer and coordinates are chosen by classifier weight energy only; correlated features and differing feature scales affect their ranking.',
                'Each step has only eight held-out answers and training/checkpoint states differ. The holdout has been used in earlier exploratory analysis.',
                'Random100 is a single deterministic set matched by LoRA tensor, not a distribution or significance test.',
                'The dataset conflates function with source task, output format, content, and language.'],
            'elapsed_seconds':round(time.monotonic()-start,1),'finished_utc':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'summary.json',report)
        write_json(status,{'status':'complete','steps':8,'answers':len(results),'elapsed_seconds':report['elapsed_seconds']})
        print('FEATURE_ABLATION_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)
    except BaseException as exc:
        write_json(status,{'status':'failed_or_interrupted','exception_type':type(exc).__name__,
            'message':str(exc),'traceback':traceback.format_exc(),'completed_answers':len(results)})
        raise


if __name__=='__main__': main()
