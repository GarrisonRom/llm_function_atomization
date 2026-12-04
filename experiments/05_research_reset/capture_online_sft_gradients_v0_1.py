#!/usr/bin/env python3
"""Record actual SFT sample gradients and candidate structural span signals.

Each optimizer step averages eight individually computed sample-mean response
gradients (two per operation), clips that batch gradient, then applies AdamW.
The sample sketches are computed from those same gradients before clipping.
On a stratified subset, output-role gradients partition the same sample loss;
input-region embedding-gradient norms are recorded as sensitivity signals.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common

CONFIG=ROOT/'configs/training/online_gradient_tsne_v0_1.json'
OPS=('produce','judge','choose','change')
INPUT_MARKERS={
    'produce/number':(('Problem:','problem'),),
    'produce/span':(('Passage:','passage'),('Question:','question')),
    'judge/anli_label_only':(('Material:','material'),('Claims:','claims')),
    'judge/scifact_judge':(('Abstracts:','abstracts'),('Claims:','claims')),
    'judge/table_judge':(('Table:','table'),('Statements:','statements')),
    'choose/mcq':(('Question:','question'),('Candidates:','candidates')),
    'choose/table_choice':(('Table:','table'),),
    'change/python':(('Specification:','specification'),('Original code:','original_code'),('Public examples:','public_examples')),
    'change/redact':(('Text to replace:','target_text'),('Marker:','marker'),('Passage:','passage')),
}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def parameters_hash(names,params):
    h=hashlib.sha256()
    for name,p in zip(names,params,strict=True):
        h.update(name.encode('utf8'));h.update(str(tuple(p.shape)).encode('ascii'))
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sample_rows(rows,cfg):
    groups=collections.defaultdict(list)
    for row in rows:groups[row['operation']+'/'+row['task_kind']].append(row)
    chosen=[]
    for key,n in cfg['operation_task_quotas'].items():
        candidates=sorted(groups[key],key=lambda r:r['sample_id'])
        random.Random(f"{cfg['selection_seed']}:{key}").shuffle(candidates)
        if len(candidates)<n:raise ValueError('insufficient samples '+key)
        chosen.extend(candidates[:n])
    queues={op:[r for r in chosen if r['operation']==op] for op in OPS}
    for op,queue in queues.items():
        if len(queue)!=256:raise ValueError('operation counts not balanced')
        random.Random(f"{cfg['selection_seed']}:train_order:{op}").shuffle(queue)
    if len({r['sample_id'] for r in chosen})!=1024:raise ValueError('duplicate sample ID')
    return queues


def structured_sample_ids(queues,cfg):
    selected=set();den=cfg['structured_span_fraction_denominator']
    for key,n in cfg['operation_task_quotas'].items():
        op,task=key.split('/',1)
        candidates=sorted((r for r in queues[op] if r['task_kind']==task),key=lambda r:r['sample_id'])
        random.Random(f"{cfg['selection_seed']}:structured:{key}").shuffle(candidates)
        if len(candidates)!=n or n%den:raise ValueError('bad structural sample quota')
        selected.update(r['sample_id'] for r in candidates[:n//den])
    if len(selected)!=1024//den:raise ValueError('bad structured sample count')
    return selected


def input_token_regions(row,tokenizer,item):
    """Assign prompt tokens to coarse, contract-derived, unreviewed regions."""
    instruction=row['instruction'];key=row['operation']+'/'+row['task_kind']
    markers=INPUT_MARKERS[key];starts=[];search=0
    for marker,label in markers:
        p=instruction.find('\n'+marker,search)
        if p<0:
            starts=[];break
        starts.append((p+1,label));search=p+1+len(marker)
    if starts:
        spans=[(0,starts[0][0],'task_instruction')]
        spans += [(p,starts[j+1][0] if j+1<len(starts) else len(instruction),label)
                  for j,(p,label) in enumerate(starts)]
        parsed=True
    else:
        spans=[(0,len(instruction),'unknown_instruction')];parsed=False
    chat=tokenizer.apply_chat_template([{'role':'user','content':instruction}],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    base=chat.find(instruction)
    tokenized=tokenizer(chat,add_special_tokens=False,return_offsets_mapping=True)
    if base<0 or tokenized['input_ids']!=item['input_ids'][:item['prompt_len']]:
        raise ValueError('chat prompt offset alignment mismatch '+row['sample_id'])
    regions=[]
    for start,end in tokenized['offset_mapping']:
        if start==end or end<=base or start>=base+len(instruction):regions.append('chat_control');continue
        if start<base or end>base+len(instruction):regions.append('boundary');continue
        a,b=start-base,end-base
        matches=[role for lo,hi,role in spans if lo<=a and b<=hi]
        regions.append(matches[0] if len(matches)==1 else 'boundary')
    if len(regions)!=item['prompt_len']:raise ValueError('prompt token count mismatch')
    return regions,parsed


def project(vector,bucket,sign,dim):
    out=torch.zeros(dim,dtype=torch.float32,device='cuda')
    out.scatter_add_(0,bucket,vector*sign)
    return out


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    out=ROOT/cfg['output_directory'];partial=out.with_name(out.name+'.partial')
    if out.exists() or partial.exists():raise FileExistsError(out)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    free,total=torch.cuda.mem_get_info()
    if free < 14*1024**3:raise RuntimeError('GPU has less than 14 GiB free; avoiding contention')
    torch.cuda.set_per_process_memory_fraction(cfg['max_gpu_memory_fraction'])
    data_dir=ROOT/cfg['data_directory'];source=data_dir/'mixed_candidate_train.jsonl'
    manifest=json.loads((data_dir/'manifest.json').read_text(encoding='utf8'))
    source_sha=sha(source)
    if source_sha!=cfg['source_sha256'] or source_sha!=manifest['sample_sha256']:
        raise ValueError('training source does not match frozen data')
    with source.open(encoding='utf8') as f:rows=[json.loads(line) for line in f]
    if len(rows)!=4096:raise ValueError('unexpected source count')
    queues=sample_rows(rows,cfg)
    structured_ids=structured_sample_ids(queues,cfg)
    ann_dir=ROOT/cfg['annotation_directory']
    ann_summary=json.loads((ann_dir/'summary.json').read_text(encoding='utf8'))
    ann_path=ann_dir/'annotations.jsonl'
    if ann_summary['source_sha256']!=source_sha or sha(ann_path)!=ann_summary['annotation_sha256']:
        raise ValueError('candidate span annotations do not match frozen data')
    with ann_path.open(encoding='utf8') as f:
        annotations={row['sample_id']:row for row in map(json.loads,f) if row['sample_id'] in structured_ids}
    if set(annotations)!=structured_ids:raise ValueError('missing structured span annotations')
    random.seed(cfg['train_seed']);torch.manual_seed(cfg['train_seed']);torch.cuda.manual_seed_all(cfg['train_seed'])
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
    if not tokenizer.is_fast:raise ValueError('fast tokenizer required for input offsets')
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    encoded={}
    for op in OPS:
        for row in queues[op]:
            target=tokenizer.encode(row['target'],add_special_tokens=False)+[tokenizer.eos_token_id]
            if len(target)>cfg['limits']['max_target_tokens']:raise ValueError('oversized target '+row['sample_id'])
            encoded[row['sample_id']]=common.tokenized(tokenizer,row,row['target'],cfg['limits'])
    partial.mkdir(parents=True)
    print('ONLINE_GRADIENT_LOAD',len(encoded),'samples','free_gib',round(free/1024**3,2),flush=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    model.config.use_cache=False
    adapter=LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
        target_modules=cfg['target_modules'],bias='none',task_type=TaskType.CAUSAL_LM)
    model=get_peft_model(model,adapter).train()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not named or any('.q_proj.' not in n and '.v_proj.' not in n for n,_ in named):
        raise ValueError('unexpected trainable parameter set')
    names,params=zip(*named,strict=True)
    nparam=sum(p.numel() for p in params)
    initial_hash=parameters_hash(names,params)
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    gen=torch.Generator(device='cuda').manual_seed(cfg['sketch_seed'])
    dim=cfg['projection_dimensions']
    bucket=torch.randint(dim,(nparam,),generator=gen,device='cuda',dtype=torch.int64)
    sign=torch.randint(2,(nparam,),generator=gen,device='cuda',dtype=torch.int8).float().mul_(2).sub_(1)
    sketches=[];span_sketches=[];span_rows=[];input_span_rows=[];decomposition=[]
    anchor_vectors=[];anchor_sketches=[];anchor_norms=[];validation=[]
    step_logs=[];started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    per=cfg['per_operation_per_step'];batch=cfg['effective_batch_size']
    if per*len(OPS)!=batch or 256%per:raise ValueError('invalid balanced batch schedule')
    with (partial/'samples.jsonl').open('x',encoding='utf8',newline='\n') as sample_log:
        for step in range(256//per):
            optimizer.zero_grad(set_to_none=True)
            current=[r for op in OPS for r in queues[op][step*per:(step+1)*per]]
            random.Random(f"{cfg['selection_seed']}:within_step:{step}").shuffle(current)
            if len(current)!=batch:raise ValueError('bad batch')
            losses=[]
            for row in current:
                item=encoded[row['sample_id']];prompt_n=item['prompt_len']
                inputs=torch.tensor([item['input_ids']],dtype=torch.long,device='cuda')
                labels=torch.tensor(item['input_ids'][prompt_n:],dtype=torch.long,device='cuda')
                structured=row['sample_id'] in structured_ids
                if structured:
                    embedded=model.get_input_embeddings()(inputs).detach().requires_grad_(True)
                    logits=model(inputs_embeds=embedded,use_cache=False).logits[0,prompt_n-1:prompt_n-1+len(labels),:].float()
                else:
                    embedded=None
                    logits=model(input_ids=inputs,use_cache=False).logits[0,prompt_n-1:prompt_n-1+len(labels),:].float()
                token_losses=F.cross_entropy(logits,labels,reduction='none')
                loss=token_losses.mean()
                if not bool(torch.isfinite(loss)):raise ValueError('nonfinite sample loss')
                role_sum=None
                if structured:
                    ann=annotations[row['sample_id']]
                    roles=ann['token_roles']+['eos']
                    if len(roles)!=len(labels):raise ValueError('output role tokenization mismatch')
                    role_sum=torch.zeros(nparam,dtype=torch.float32,device='cuda')
                    for role in sorted(set(roles)):
                        ids=[j for j,value in enumerate(roles) if value==role]
                        contribution=token_losses[ids].sum()/len(roles)
                        role_grads=torch.autograd.grad(contribution,params,retain_graph=True,allow_unused=True)
                        role_vector=torch.cat([(torch.zeros_like(p,dtype=torch.float32) if g is None else g.detach().float()).reshape(-1)
                            for g,p in zip(role_grads,params,strict=True)])
                        role_sum.add_(role_vector)
                        role_sketch=project(role_vector,bucket,sign,dim)
                        span_rows.append({'span_index':len(span_sketches),'sample_index':len(sketches),
                            'sample_id':row['sample_id'],'operation':row['operation'],'task_kind':row['task_kind'],
                            'output_role':role,'target_token_positions':ids,'target_token_count':len(ids),
                            'relative_to_full_response_token_count':len(ids)/len(roles),
                            'parameter_gradient_norm':float(torch.linalg.vector_norm(role_vector)),
                            'annotation_status':'unreviewed_candidate'})
                        span_sketches.append(role_sketch.detach().cpu().numpy().astype(np.float32))
                        del contribution,role_grads,role_vector,role_sketch
                    grads_with_input=torch.autograd.grad(loss,params+(embedded,),allow_unused=True)
                    grads=grads_with_input[:-1];input_grad=grads_with_input[-1]
                    if input_grad is None:raise ValueError('missing input embedding gradient')
                    input_roles,parsed=input_token_regions(row,tokenizer,item)
                    token_norms=torch.linalg.vector_norm(input_grad.detach()[0,:prompt_n,:].float(),dim=1).cpu().numpy()
                    summaries=[]
                    for role in sorted(set(input_roles)):
                        positions=[j for j,value in enumerate(input_roles) if value==role]
                        values=token_norms[positions]
                        summaries.append({'role':role,'token_positions':positions,'token_count':len(positions),
                            'sum_token_embedding_gradient_norm':float(np.sum(values)),
                            'mean_token_embedding_gradient_norm':float(np.mean(values))})
                    input_span_rows.append({'sample_index':len(sketches),'sample_id':row['sample_id'],
                        'operation':row['operation'],'task_kind':row['task_kind'],
                        'parsed_expected_markers':parsed,'input_regions':summaries,
                        'note':'Candidate regions; norms measure local loss sensitivity to embedding perturbations.'})
                    del grads_with_input,input_grad,token_norms
                else:
                    grads=torch.autograd.grad(loss,params,allow_unused=True)
                pieces=[]
                for param,grad in zip(params,grads,strict=True):
                    g=torch.zeros_like(param,dtype=torch.float32) if grad is None else grad.detach().float()
                    pieces.append(g.reshape(-1))
                    if param.grad is None:param.grad=(g/batch).to(param.dtype)
                    else:param.grad.add_(g.to(param.dtype),alpha=1/batch)
                vector=torch.cat(pieces)
                norm=torch.linalg.vector_norm(vector)
                if not bool(torch.isfinite(vector).all()) or float(norm)<=1e-20:
                    raise ValueError('zero or nonfinite sample gradient')
                if structured:
                    relative=float(torch.linalg.vector_norm(role_sum-vector)/norm)
                    decomposition.append({'sample_index':len(sketches),'sample_id':row['sample_id'],
                                          'relative_l2_error':relative})
                    del role_sum
                sketch=project(vector,bucket,sign,dim)
                sketch_norm=torch.linalg.vector_norm(sketch)
                if not bool(torch.isfinite(sketch).all()) or float(sketch_norm)<=1e-20:
                    raise ValueError('invalid gradient sketch')
                index=len(sketches)
                if anchor_vectors:
                    exact=[float(torch.dot(vector,a)/(norm*n)) for a,n in zip(anchor_vectors,anchor_norms,strict=True)]
                    approx=[float(torch.dot(sketch,a)/(sketch_norm*torch.linalg.vector_norm(a))) for a in anchor_sketches]
                    validation.extend({'sample_index':index,'anchor_index':j,'exact_cosine':e,'sketch_cosine':s}
                        for j,(e,s) in enumerate(zip(exact,approx,strict=True)))
                if index<batch:
                    anchor_vectors.append(vector.detach().clone());anchor_sketches.append(sketch.detach().clone())
                    anchor_norms.append(norm.detach().clone())
                sketches.append(sketch.detach().cpu().numpy().astype(np.float32))
                losses.append(float(loss.detach().cpu()))
                record={'sample_index':index,'step_before_update':step,'sample_id':row['sample_id'],
                    'operation':row['operation'],'task_kind':row['task_kind'],'language':row.get('language') or 'unknown',
                    'source_dataset':row['source']['dataset_id'],'input_tokens_including_chat':prompt_n,
                    'target_tokens_with_eos':len(labels),'sample_loss':losses[-1],
                    'full_gradient_norm':float(norm),'sketch_gradient_norm':float(sketch_norm),
                    'structured_span_diagnostic':structured}
                sample_log.write(json.dumps(record,ensure_ascii=False)+'\n')
                del inputs,labels,logits,loss,token_losses,grads,pieces,vector,norm,sketch,sketch_norm,embedded
            preclip=float(torch.nn.utils.clip_grad_norm_(params,cfg['clip_threshold'],error_if_nonfinite=True))
            optimizer.step()
            step_logs.append({'step':step+1,'examples_seen':len(sketches),'mean_sample_loss':statistics_mean(losses),
                'preclip_batch_gradient_norm':preclip,'elapsed_seconds':time.perf_counter()-started})
            sample_log.flush()
            if step==0 or (step+1)%8==0:
                print('ONLINE_GRADIENT_TRAIN','step',step+1,'samples',len(sketches),
                    'seconds',round(time.perf_counter()-started,1),flush=True)
    matrix=np.stack(sketches)
    if matrix.shape!=(1024,dim) or not np.isfinite(matrix).all():raise ValueError('invalid sketch matrix')
    np.save(partial/'gradient_countsketch_float32.npy',matrix,allow_pickle=False)
    span_matrix=np.stack(span_sketches)
    if len(input_span_rows)!=len(structured_ids) or span_matrix.shape!=(len(span_rows),dim):
        raise ValueError('invalid structured span capture')
    np.save(partial/'output_role_gradient_countsketch_float32.npy',span_matrix,allow_pickle=False)
    for name,rows_to_write in (('output_role_spans.jsonl',span_rows),('input_region_sensitivity.jsonl',input_span_rows),
                               ('span_decomposition.jsonl',decomposition)):
        with (partial/name).open('x',encoding='utf8',newline='\n') as f:
            for row in rows_to_write:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (partial/'training_steps.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in step_logs:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (partial/'sketch_validation.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in validation:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    errors=np.array([abs(row['exact_cosine']-row['sketch_cosine']) for row in validation])
    decomposition_errors=np.array([row['relative_l2_error'] for row in decomposition])
    model.save_pretrained(partial/'adapter',safe_serialization=True)
    report={'status':'complete','scope':'new single-seed short SFT; actual training sample gradients; no final test',
        'config_sha256':sha(CONFIG),'source_training_sha256':source_sha,'source_manifest_sha256':sha(data_dir/'manifest.json'),
        'script_sha256':sha(Path(__file__)),'annotation_sha256':sha(ann_path),
        'model':cfg['model'],'model_config_sha256':sha(ROOT/cfg['model']/'config.json'),
        'initial_trainable_sha256':initial_hash,'trainable_parameters':nparam,'samples':len(sketches),'optimizer_steps':len(step_logs),
        'per_operation_counts':{op:len(queues[op]) for op in OPS},'countsketch_dimensions':dim,'countsketch_seed':cfg['sketch_seed'],
        'countsketch_note':'Independent uniform bucket and sign per ordered trainable parameter; shared fixed linear map for all samples.',
        'anchor_cosine_validation':{'n_pairs':len(validation),'anchor_n':len(anchor_vectors),
            'median_absolute_error':float(np.median(errors)),'p95_absolute_error':float(np.quantile(errors,.95)),
            'max_absolute_error':float(np.max(errors))},
        'structured_spans':{'sample_count':len(input_span_rows),'output_role_count':len(span_rows),
            'input_marker_parse_failures':sum(not r['parsed_expected_markers'] for r in input_span_rows),
            'role_gradient_sum_vs_full_relative_l2_median':float(np.median(decomposition_errors)),
            'role_gradient_sum_vs_full_relative_l2_p95':float(np.quantile(decomposition_errors,.95)),
            'role_gradient_sum_vs_full_relative_l2_max':float(np.max(decomposition_errors))},
        'file_sha256':{name:sha(partial/name) for name in ('samples.jsonl','training_steps.jsonl',
            'sketch_validation.jsonl','gradient_countsketch_float32.npy','output_role_gradient_countsketch_float32.npy',
            'output_role_spans.jsonl','input_region_sensitivity.jsonl','span_decomposition.jsonl','adapter/adapter_model.safetensors')},
        'train_seconds':time.perf_counter()-started,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
        'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'torch':torch.__version__,
        'transformers':transformers.__version__,'peft':peft.__version__,'numpy':np.__version__,
        'limitations':cfg['limitations']}
    (partial/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(partial,out)
    print('ONLINE_GRADIENT_CAPTURE_COMPLETE',str(out),'summary_sha256',sha(out/'summary.json'),flush=True)


def statistics_mean(values):
    return sum(values)/len(values)


if __name__=='__main__':main()
