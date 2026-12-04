#!/usr/bin/env python3
"""Full SFT with effective-batch loss reduction and clipping interventions."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common

CONFIG=ROOT/'configs/training/scm_method_factorial_v0_1.json'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'


def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]


def identity(value):
    return f"{value['condition']}_seed{value['seed']}"


def named_groups(model):
    groups={'q_proj':[],'v_proj':[]}
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        matches=[key for key in groups if '.'+key+'.' in name]
        if len(matches)!=1: raise ValueError('unexpected trainable parameter '+name)
        groups[matches[0]].append(p)
    if any(not v for v in groups.values()): raise ValueError('empty trainable group')
    return groups


def snapshot(groups):
    return {key:[(p.detach().clone(),p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
                 for p in params] for key,params in groups.items()}


def telemetry(groups,prior,optimizer):
    result={}
    with torch.no_grad():
        for key,params in groups.items():
            grad2=delta2=dot=first2=second2=0.0
            for p,(old,g) in zip(params,prior[key],strict=True):
                d=(p.detach()-old).float();g=g.float()
                grad2+=float(g.square().sum().item());delta2+=float(d.square().sum().item())
                dot+=float((d*g).sum().item())
                state=optimizer.state.get(p,{})
                if 'exp_avg' in state: first2+=float(state['exp_avg'].float().square().sum().item())
                if 'exp_avg_sq' in state: second2+=float(state['exp_avg_sq'].float().square().sum().item())
            grad=math.sqrt(grad2);delta=math.sqrt(delta2)
            result[key]={'preclip_gradient_l2':grad,'actual_update_l2':delta,
                         'update_vs_negative_gradient_cosine':(-dot/(grad*delta)) if grad>0 and delta>0 else None,
                         'adam_first_moment_l2':math.sqrt(first2),'adam_second_moment_l2':math.sqrt(second2)}
    return result


def checkpoint(destination,step,model,optimizer,seed,epoch,offset,order_sha):
    p=destination/'checkpoints'/f'step_{step:04d}'
    if p.exists(): raise FileExistsError(p)
    p.mkdir(parents=True)
    model.save_pretrained(p/'adapter',safe_serialization=True)
    # Trusted local files only: optimizer state is pickle-based and must not be loaded from untrusted sources.
    torch.save({'step':step,'seed':seed,'epoch':epoch,'next_batch_offset':offset,
                'optimizer_state_dict':optimizer.state_dict(),'torch_cpu_rng':torch.get_rng_state(),
                'torch_cuda_rng':torch.cuda.get_rng_state_all(),'training_order_sha256_prefix':order_sha},
               p/'optimizer_rng.pt')
    (p/'metadata.json').write_text(json.dumps({'step':step,'epoch':epoch,'next_batch_offset':offset,
        'optimizer_format':'torch.save, trusted local use only'},indent=2)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--condition',required=True);ap.add_argument('--seed',type=int,required=True)
    args=ap.parse_args();cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    if args.condition not in cfg['conditions'] or args.seed not in cfg['seeds']: raise ValueError('unknown condition or seed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    label=identity(vars(args));dest=DEST/'adapters'/label
    if dest.exists():raise FileExistsError(dest)
    loc_cfg=ROOT/cfg['location_config'];data_dir=ROOT/cfg['data_directory']
    loc=json.loads(loc_cfg.read_text(encoding='utf8'));manifest=json.loads((data_dir/'manifest.json').read_text(encoding='utf8'))
    source=data_dir/'mixed_candidate_train.jsonl'
    if manifest['config_sha256']!=common.digest(loc_cfg) or manifest['sample_sha256']!=common.digest(source):
        raise ValueError('data provenance mismatch')
    rows=read(source)
    if len(rows)!=4096 or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('unexpected frozen train rows')
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    tok=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    encoded=[common.tokenized(tok,r,r['target'],cfg['limits']) for r in rows]
    response_counts=[sum(v!=-100 for v in item['labels'][1:]) for item in encoded]
    if any(n<=0 for n in response_counts):raise ValueError('empty target')
    model=AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=cfg['lora_r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
        target_modules=cfg['target_modules'],bias='none',task_type=TaskType.CAUSAL_LM))
    model.train();groups=named_groups(model)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    cond=cfg['conditions'][args.condition]
    micro=cfg['micro_batch_size'];accum=cfg['gradient_accumulation_steps'];effective=micro*accum
    if effective!=8:raise ValueError('unexpected effective batch size')
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    step=seen=input_tokens=target_tokens=0; clipping_count=0; order_hash=hashlib.sha256()
    if args.condition=='token_clip' and 0 in cfg['checkpoint_steps_for_token_clip']:
        checkpoint(dest,0,model,optimizer,args.seed,0,0,order_hash.hexdigest())
    with (dest/'train_log.jsonl').open('x',encoding='utf8',newline='\n') as log:
        for epoch in range(cfg['train_epochs']):
            order=list(range(len(rows)));random.Random(args.seed+epoch).shuffle(order)
            window=128
            order=[i for j in range(0,len(order),window)
                   for i in sorted(order[j:j+window],key=lambda k:len(encoded[k]['input_ids']))]
            for offset in range(0,len(order),effective):
                index=order[offset:offset+effective]
                counts=[response_counts[i] for i in index]
                n_tokens=sum(counts);n_examples=len(index)
                if n_tokens<=0 or n_examples==0:raise ValueError('invalid effective batch')
                optimizer.zero_grad(set_to_none=True)
                total_nll=0.0;sample_mean_sum=0.0;weights=collections.Counter()
                for i,n in zip(index,counts,strict=True):
                    weights[rows[i]['operation']]+=(n/n_tokens if cond['reduction']=='token_mean' else 1/n_examples)
                    order_hash.update((rows[i]['sample_id']+'\n').encode('utf8'))
                for part_start in range(0,n_examples,micro):
                    part=index[part_start:part_start+micro]
                    batch=common.batch_pad([encoded[i] for i in part],tok.pad_token_id,'cuda')
                    output=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False)
                    shifted=batch['labels'][:,1:];mask=shifted.ne(-100)
                    selected=output.logits[:,:-1,:][mask].float()
                    token_losses=F.cross_entropy(selected,shifted[mask],reduction='none')
                    item_ids=torch.arange(len(part),device='cuda').unsqueeze(1).expand_as(shifted)[mask]
                    item_sums=torch.zeros(len(part),device='cuda',dtype=token_losses.dtype).scatter_add(0,item_ids,token_losses)
                    item_counts=mask.sum(dim=1)
                    if any(int(item_counts[j])!=response_counts[i] for j,i in enumerate(part)):
                        raise ValueError('target count mismatch')
                    part_sum=token_losses.sum();part_sample_mean=(item_sums/item_counts).sum()
                    loss=(part_sum/n_tokens if cond['reduction']=='token_mean' else part_sample_mean/n_examples)
                    if not torch.isfinite(loss):raise ValueError('non-finite loss')
                    loss.backward();total_nll+=float(part_sum.detach().item());sample_mean_sum+=float(part_sample_mean.detach().item())
                    seen+=len(part);input_tokens+=int(batch['attention_mask'].sum());target_tokens+=int(mask.sum())
                    del output,selected,token_losses,batch
                measure=step==0 or (step+1)%cfg['telemetry_interval_steps']==0
                prior=snapshot(groups) if measure else None
                max_norm=cfg['clip_threshold'] if cond['clip'] else float('inf')
                norm=float(torch.nn.utils.clip_grad_norm_(params,max_norm,error_if_nonfinite=True).item())
                scale=min(1.0,cfg['clip_threshold']/(norm+1e-6)) if cond['clip'] else 1.0
                clipping_count+=int(cond['clip'] and norm>cfg['clip_threshold'])
                optimizer.step();step+=1
                record={'epoch':epoch+1,'step':step,'examples_seen':seen,'examples_in_step':n_examples,
                        'target_tokens_in_step':n_tokens,'token_mean_nll':total_nll/n_tokens,
                        'sample_mean_nll':sample_mean_sum/n_examples,'selected_loss':total_nll/n_tokens if cond['reduction']=='token_mean' else sample_mean_sum/n_examples,
                        'nominal_weights_by_operation':dict(weights),'preclip_grad_norm':norm,'clip_scale':scale,
                        'learning_rate':optimizer.param_groups[0]['lr'],'elapsed_seconds':round(time.perf_counter()-started,3)}
                if measure:
                    record['groups']=telemetry(groups,prior,optimizer)
                    record['allocated_gpu_gib']=torch.cuda.memory_allocated()/1024**3
                    record['reserved_gpu_gib']=torch.cuda.memory_reserved()/1024**3
                log.write(json.dumps(record)+'\n');log.flush()
                if step==1 or step%128==0:print('SCM_TRAIN',label,json.dumps({k:record[k] for k in ('step','selected_loss','preclip_grad_norm','clip_scale','elapsed_seconds')}),flush=True)
                if args.condition=='token_clip' and step in cfg['checkpoint_steps_for_token_clip']:
                    checkpoint(dest,step,model,optimizer,args.seed,epoch,offset+len(index),order_hash.hexdigest())
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    model.save_pretrained(dest/'adapter',safe_serialization=True)
    result={'status':'complete','condition':label,'intervention':args.condition,'seed':args.seed,
            'method':'ordinary_lora_sft','samples':len(rows),'examples_seen':seen,'optimizer_steps':step,
            'processed_nonpadding_tokens':input_tokens,'response_target_tokens':target_tokens,
            'training_order_sha256':order_hash.hexdigest(),'data_sha256':manifest['sample_sha256'],
            'data_manifest_sha256':common.digest(data_dir/'manifest.json'),
            'config_sha256':common.digest(loc_cfg),'intervention_config_sha256':common.digest(CONFIG),
            'training_script_sha256':common.digest(Path(__file__)),'reduction':cond['reduction'],'clip':cond['clip'],
            'clip_threshold':cfg['clip_threshold'] if cond['clip'] else None,'clipped_steps':clipping_count,
            'trainable_parameters':sum(p.numel() for p in params),'optimizer':'AdamW',
            'micro_batch_size':micro,'gradient_accumulation_steps':accum,
            'training_seconds_excluding_load_including_checkpoints':seconds,
            'max_allocated_gpu_gib':torch.cuda.max_memory_allocated()/1024**3,
            'max_reserved_gpu_gib':torch.cuda.max_memory_reserved()/1024**3,
            'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':transformers.__version__,
            'peft':peft.__version__,'dtype':'bfloat16','limitations':cfg['limitations']}
    (dest/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('SCM_TRAIN_COMPLETE',label,json.dumps({k:result[k] for k in ('optimizer_steps','clipped_steps','training_seconds_excluding_load_including_checkpoints','training_order_sha256')}),flush=True)


if __name__=='__main__':main()
