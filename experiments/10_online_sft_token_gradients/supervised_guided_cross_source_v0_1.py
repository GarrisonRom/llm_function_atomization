#!/usr/bin/env python3
"""Evaluate the guided SFT arms on source-disjoint natural development tasks."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
import traceback

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/supervised_guided_cross_source_v0_1.json'
CORE = ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py'


def module():
    spec=importlib.util.spec_from_file_location('guided_core',CORE)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


core=module()


def atomic(path, value):
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    os.replace(tmp,path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rank(*parts):
    return hashlib.sha256('|'.join(map(str,parts)).encode('utf8')).hexdigest()


def render(row):
    op=row['operation']; source=row['source']['dataset_id']; family=row['function_id']
    inp=row['input']; ref=row['reference']
    if (op,source,family)==('produce','dolly_15k','summarization_given_material'):
        if not isinstance(ref.get('output_text'),str): raise ValueError('missing summarization reference')
        prompt=inp['instruction']+'\n\nMaterial:\n'+inp['material']
        return prompt,ref['output_text'],'summary'
    if (op,source,family)==('judge','halueval_mirror','response_hallucination_given_material'):
        prompt=('Using only the material and question, assess whether the response contains unsupported or contradictory '
                'information. Begin your answer with exactly NON_HALLUCINATED or HALLUCINATED, followed by a brief reason.'
                '\n\nMaterial:\n'+inp['material']+'\n\nQuestion:\n'+inp['question']+'\n\nResponse:\n'+inp['response'])
        value=ref['label'].upper()
        if value not in ('NON_HALLUCINATED','HALLUCINATED'): raise ValueError('unexpected HaluEval label')
        return prompt,value,'label'
    if (op,source,family)==('choose','oasst1','source_human_ranked_response_preference'):
        conversation='\n'.join(str(x['role'])+': '+str(x['content']) for x in inp['conversation'])
        options=inp['candidates']
        if sorted(x['id'] for x in options)!=['A','B']: raise ValueError('unexpected response choices')
        prompt=('Choose the stronger response to the conversation. Begin your answer with exactly A or B, '
                'followed by a brief reason.\n\nConversation:\n'+conversation+'\n\n'+
                '\n\n'.join(x['id']+': '+x['text'] for x in options))
        value=ref['answer_id']
        if value not in ('A','B'): raise ValueError('unexpected OASST label')
        return prompt,value,'label'
    if op=='change' and source=='coedit' and family in ('coedit_gec','coedit_paraphrase'):
        return inp['instruction_and_text'],ref['edited_text'],'edited_text'
    return None


def prepare(cfg):
    dest=ROOT/cfg['output_directory']
    if dest.exists(): raise FileExistsError('refusing to overwrite '+str(dest))
    path=ROOT/cfg['dataset_path']
    if core.sha(path)!=cfg['expected_dataset_sha256']: raise ValueError('source dataset digest differs')
    primary=ROOT/cfg['primary_directory']
    primary_plan=read(primary/'plan.json')
    if primary_plan.get('status')!='prepared': raise ValueError('primary experiment plan unavailable')
    primary_cfg=read(ROOT/'configs/training/supervised_guided_sft_v0_1.json')
    seen_inputs=set()
    for split in ['candidate_train','candidate_validation']:
        for row in core.read_gzip(ROOT/primary_cfg['dataset_directory']/(split+'.jsonl.gz')):
            seen_inputs.add(rank(' '.join(row['prompt'].casefold().split())))
            # Existing source context groups hash the original conversation, not this rendered instruction.
    tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
    pools={op:[] for op in cfg['operations']}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('candidate_split')!='candidate_validation': continue
            item=render(row)
            if item is None: continue
            prompt,reference,kind=item
            if not isinstance(prompt,str) or not isinstance(reference,str) or not prompt.strip() or not reference.strip():
                continue
            if rank(' '.join(prompt.casefold().split())) in seen_inputs: continue
            messages=[{'role':'user','content':prompt}]
            prompt_ids=list(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))
            target=list(tokenizer.encode(reference,add_special_tokens=False))+[tokenizer.eos_token_id]
            if len(prompt_ids)+len(target)>cfg['max_total_tokens'] or len(prompt_ids)+cfg['max_new_tokens']>cfg['max_total_tokens']:
                continue
            pools[row['operation']].append({'sample_id':row['sample_id'],'operation':row['operation'],
                'source':row['source'],'group_keys':row['group_keys'],'prompt':prompt,'reference':reference,'kind':kind,
                'function_id':row['function_id'],'tokenized':{'input_ids':prompt_ids+target,'prompt_length':len(prompt_ids)}})
    selected=[]
    for op in cfg['operations']:
        pool=sorted(pools[op],key=lambda row:rank(cfg['seed'],op,row['sample_id']))
        used_groups=set(); counts=Counter(); chosen=[]
        for row in pool:
            groups=set(row['group_keys'])
            if groups & used_groups: continue
            if op=='judge':
                stratum=row['reference']
                limit=cfg['samples_per_operation']//2
            elif op=='choose':
                stratum=row['reference']
                limit=cfg['samples_per_operation']//2
            elif op=='change':
                stratum=row['function_id']
                limit=cfg['samples_per_operation']//2
            else:
                stratum='all'; limit=cfg['samples_per_operation']
            if counts[stratum]>=limit: continue
            chosen.append(row); counts[stratum]+=1; used_groups.update(groups)
            if len(chosen)==cfg['samples_per_operation']: break
        if len(chosen)!=cfg['samples_per_operation']:
            raise ValueError('insufficient disjoint and token-bounded samples for '+op+': '+str(counts))
        selected.extend(chosen)
    dest.mkdir(parents=True)
    with (dest/'development_samples.jsonl').open('x',encoding='utf8',newline='\n') as stream:
        for row in selected: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    plan={'status':'prepared','config_sha256':core.sha(CONFIG),'script_sha256':core.sha(Path(__file__)),
          'dataset_sha256':core.sha(path),'primary_plan_sha256':core.sha(primary/'plan.json'),
          'sample_file_sha256':core.sha(dest/'development_samples.jsonl'),
          'by_operation':dict(Counter(row['operation'] for row in selected)),
          'strata':{op:dict(Counter((r['reference'] if op in ('judge','choose') else r['function_id'])
                                    for r in selected if r['operation']==op)) for op in cfg['operations']},
          'limitations':cfg['limitations']}
    atomic(dest/'plan.json',plan)
    print('CROSS_SOURCE_PREPARED',json.dumps({'counts':plan['by_operation'],'strata':plan['strata']}),flush=True)


def parse_answer(text, operation):
    text=text.strip()
    if operation=='judge':
        match=re.match(r'^(NON[ _-]?HALLUCINATED|HALLUCINATED)\b',text,flags=re.I)
        if not match: return None
        return 'NON_HALLUCINATED' if re.sub(r'[ _-]','',match.group(1)).upper()=='NONHALLUCINATED' else 'HALLUCINATED'
    if operation=='choose':
        match=re.match(r'^(?:\*\*)?\(?([AB])\)?(?:\*\*)?(?:[\s:.)\-]|$)',text,flags=re.I)
        return match.group(1).upper() if match else None
    return None


def arm(cfg,operation,name):
    if operation not in cfg['operations'] or name not in cfg['arms']: raise ValueError('unknown arm')
    out=ROOT/cfg['output_directory']; plan=read(out/'plan.json')
    if (plan['status']!='prepared' or plan['config_sha256']!=core.sha(CONFIG) or
        plan['script_sha256']!=core.sha(Path(__file__)) or plan['sample_file_sha256']!=core.sha(out/'development_samples.jsonl')):
        raise ValueError('cross-source plan differs')
    source=ROOT/cfg['primary_directory']/'arms'/operation/name
    train_result=read(source/'result.json')
    if train_result['status']!='complete' or train_result['adapter_sha256']!=core.sha(source/'adapter/adapter_model.safetensors'):
        raise ValueError('primary adapter incomplete or changed')
    dest=out/'arms'/operation/name
    if dest.exists(): raise FileExistsError('refusing to overwrite '+str(dest))
    dest.mkdir(parents=True); status=dest/'status.json'; start=time.monotonic()
    atomic(status,{'status':'initializing','operation':operation,'arm':name})
    try:
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<cfg['gpu_min_free_gib']*1024**3:
            raise RuntimeError('insufficient GPU memory')
        if shutil.disk_usage(out).free<cfg['disk_min_remaining_gib']*1024**3:
            raise RuntimeError('disk reserve unavailable')
        torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction']); torch.set_num_threads(2)
        logging.set_verbosity_error(); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
        tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
        base=AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'],local_files_only=True,
             torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
        base.config.use_cache=True
        model=PeftModel.from_pretrained(base,source/'adapter',is_trainable=False).eval()
        rows=[json.loads(x) for x in (out/'development_samples.jsonl').read_text(encoding='utf8').splitlines()]
        rows=[r for r in rows if r['operation']==operation]
        if len(rows)!=cfg['samples_per_operation']: raise ValueError('sample count differs')
        per=[]
        with torch.inference_mode():
            for i,row in enumerate(rows):
                nll=float(core.model_loss(model,row))
                answer=None; parsed=None
                if i<cfg['generation_samples'][operation]:
                    enc=row['tokenized']; prompt=enc['input_ids'][:enc['prompt_length']]
                    ids=torch.tensor([prompt],device='cuda',dtype=torch.long)
                    generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                        max_new_tokens=cfg['max_new_tokens'],do_sample=False,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                    answer=tokenizer.decode(generated[0,len(prompt):],skip_special_tokens=True)
                    parsed=parse_answer(answer,operation)
                per.append({'sample_id':row['sample_id'],'operation':operation,'source':row['source']['dataset_id'],
                            'reference_nll':nll,'reference':row['reference'],'generated':answer,'parsed_label':parsed})
                atomic(status,{'status':'evaluating','operation':operation,'arm':name,'completed':i+1,'total':len(rows)})
                print('CROSS_SOURCE_SAMPLE',operation,name,i+1,'/',len(rows),flush=True)
        nll=sum(x['reference_nll'] for x in per)/len(per)
        generated=[x for x in per if x['generated'] is not None]
        if operation in ('judge','choose'):
            matches=sum(x['parsed_label']==x['reference'] for x in generated)
            undecidable=sum(x['parsed_label'] is None for x in generated)
            accuracy={'n':len(generated),'parsed_label_matches_reference':matches,'unparsed':undecidable,
                      'mismatches_including_unparsed':len(generated)-matches}
        else: accuracy=None
        with (dest/'per_sample.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for row in per: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        result={'status':'complete','operation':operation,'arm':name,'n':len(rows),'mean_reference_nll':nll,
                'exp_mean_reference_nll':math.exp(min(nll,30)),'label_outcomes':accuracy,
                'adapter_sha256':train_result['adapter_sha256'],'elapsed_seconds':round(time.monotonic()-start,2),
                'limitations':cfg['limitations']}
        atomic(dest/'result.json',result); atomic(status,{'status':'complete',**result})
        print('CROSS_SOURCE_COMPLETE',operation,name,json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException as exc:
        atomic(status,{'status':'failed_or_interrupted','operation':operation,'arm':name,
                       'error':str(exc),'traceback':traceback.format_exc()})
        raise


def summarize(cfg):
    out=ROOT/cfg['output_directory']; result={}
    for op in cfg['operations']:
        result[op]={}
        for name in cfg['arms']:
            r=read(out/'arms'/op/name/'result.json')
            if r['status']!='complete': raise ValueError('incomplete arm')
            result[op][name]={'n':r['n'],'mean_reference_nll':r['mean_reference_nll'],
                              'label_outcomes':r['label_outcomes']}
        baseline=result[op]['ordinary_sft']['mean_reference_nll']
        for value in result[op].values(): value['nll_difference_from_ordinary']=value['mean_reference_nll']-baseline
    atomic(out/'summary.json',{'status':'complete_exploratory','results':result,'limitations':cfg['limitations'],
                               'completed_utc':datetime.now(timezone.utc).isoformat()})
    print('CROSS_SOURCE_ALL_COMPLETE',json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['prepare','arm','summary'])
    parser.add_argument('--operation'); parser.add_argument('--arm'); args=parser.parse_args()
    cfg=read(CONFIG)
    if cfg['gpu_max_memory_fraction']>.4 or cfg['disk_min_remaining_gib']<35: raise ValueError('resource contract invalid')
    if args.action=='prepare': prepare(cfg)
    elif args.action=='arm': arm(cfg,args.operation,args.arm)
    else: summarize(cfg)


if __name__=='__main__': main()
