#!/usr/bin/env python3
"""Compute dev-only teacher-forced PPL for matched references and saved outputs."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
LOCATION=ROOT/'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2'
DATA=LOCATION/'data'
CONFIG=ROOT/'configs/training/lora_location_corrected_v0_2.json'
PROTOCOL=ROOT/'docs/research/ppl_evaluation_protocol_v0_1.md'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/location_ppl_v0_1'
OPS=('produce','judge','choose','change')
CONDITIONS=('qv_r8','qkvo_r4','qkvo_r8','attention_mlp_r8')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()


def read(p):
    rows=[json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
    ids=[r['sample_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate sample IDs '+str(p))
    return rows


def model_hashes(model_dir):
    # Identity of full weights and tokenization, not just a mutable model path.
    files=sorted(p for p in model_dir.iterdir() if p.is_file() and (
        p.name.endswith(('.safetensors','.json','.model','.txt'))))
    return {p.name:sha(p) for p in files}


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    dm=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    if dm['config_sha256']!=sha(CONFIG): raise ValueError('config mismatch')
    manifest=collections.OrderedDict()
    data={}
    for op in OPS:
        source=DATA/f'{op}_candidate_validation.jsonl'
        if sha(source)!=dm['files'][source.name]['sha256']: raise ValueError('data hash mismatch')
        rows=read(source)
        data[op]={'rows':rows,'predictions':{}}
        manifest[str(source.relative_to(ROOT))]=sha(source)
        for name in CONDITIONS:
            path=LOCATION/'evaluation'/op/name/'predictions.jsonl'
            preds=read(path)
            by_id={x['sample_id']:x for x in preds}
            if set(by_id)!={x['sample_id'] for x in rows}: raise ValueError('prediction IDs mismatch '+str(path))
            data[op]['predictions'][name]=by_id
            manifest[str(path.relative_to(ROOT))]=sha(path)
    for name in CONDITIONS:
        folder=LOCATION/'adapters'/name
        r=json.loads((folder/'result.json').read_text(encoding='utf8'))
        if r['status']!='complete' or r['config_sha256']!=sha(CONFIG) or r['data_sha256']!=dm['sample_sha256']:
            raise ValueError('training provenance mismatch '+name)
        for p in sorted((folder/'adapter').glob('*')):
            if p.is_file(): manifest[str(p.relative_to(ROOT))]=sha(p)
    model_dir=ROOT/cfg['model']
    model_files=model_hashes(model_dir)
    if not any(n.endswith('.safetensors') for n in model_files): raise ValueError('no model weights found')
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    prompts={}
    limit=int(getattr(tok,'model_max_length',32768))
    if limit>10000000: raise ValueError('tokenizer context limit unknown')
    for op in OPS:
        for row in data[op]['rows']:
            p=tok.apply_chat_template([{'role':'user','content':row['instruction']}],tokenize=False,
                                      add_generation_prompt=True,enable_thinking=False)
            prompts[(op,row['sample_id'])]=tok.encode(p,add_special_tokens=False)
    started=time.perf_counter()
    base=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    DEST.mkdir(parents=True)
    aggregates=collections.defaultdict(lambda:{'n':0,'scored':0,'missing':0,'total_tokens':0,'nll_sum':0.0,'per_example_nll':[]})
    output_path=DEST/'per_sample.jsonl'

    def evaluate(model,op,row,text,mode,condition,handle):
        prefix=prompts[(op,row['sample_id'])]
        ids=tok.encode(text,add_special_tokens=False)
        result={'operation':op,'sample_id':row['sample_id'],'task_kind':row['task_kind'],
                'language':row['language'],'stratum':row['stratum'],'dataset_id':row['source']['dataset_id'],
                'mode':mode,'condition':condition,'target_tokens':len(ids),'status':'ok'}
        if not ids:
            result.update({'status':'empty_target','nll_sum':None,'mean_nll':None,'ppl':None})
        elif len(prefix)+len(ids)>limit:
            result.update({'status':'context_overflow','nll_sum':None,'mean_nll':None,'ppl':None})
        else:
            x=torch.tensor([prefix+ids],dtype=torch.long,device='cuda')
            with torch.inference_mode():
                logits=model(input_ids=x,use_cache=False).logits[0,len(prefix)-1:len(prefix)+len(ids)-1,:].float()
                labels=torch.tensor(ids,device='cuda',dtype=torch.long)
                nll=float(F.cross_entropy(logits,labels,reduction='sum').item())
            if not math.isfinite(nll): raise ValueError('non-finite NLL '+str(result))
            mean=nll/len(ids)
            result.update({'nll_sum':nll,'mean_nll':mean,'ppl':math.exp(mean) if mean<700 else None})
        handle.write(json.dumps(result,ensure_ascii=False)+'\n')
        for gt,gv in [('overall','all'),('operation',op),('task',op+'/'+row['task_kind']),
                      ('language',op+'/'+row['language']),('stratum',row['stratum']),
                      ('source',op+'/'+row['source']['dataset_id'])]:
            agg=aggregates[(mode,condition,gt,gv)]
            agg['n']+=1
            if result['status']=='ok':
                agg['scored']+=1;agg['total_tokens']+=len(ids);agg['nll_sum']+=result['nll_sum']
                agg['per_example_nll'].append(result['mean_nll'])
            else: agg['missing']+=1

    def reference_pass(model,name,handle):
        for op in OPS:
            for row in data[op]['rows']:
                evaluate(model,op,row,row['target'],'reference_answer_ppl',name,handle)
            print('PPL_REFERENCE',name,op,'done',flush=True)

    with output_path.open('x',encoding='utf8',newline='\n') as handle:
        reference_pass(base,'base',handle)
        for op in OPS:
            for name in CONDITIONS:
                for row in data[op]['rows']:
                    answer=data[op]['predictions'][name][row['sample_id']]['final_output']
                    evaluate(base,op,row,answer,'base_model_generated_text_ppl',name,handle)
                print('PPL_GENERATED',name,op,'done',flush=True)
        for name in CONDITIONS:
            model=PeftModel.from_pretrained(base,LOCATION/'adapters'/name/'adapter',is_trainable=False).eval()
            reference_pass(model,name,handle)
            base=model.unload().eval()
            del model
    groups=[]
    for (mode,condition,gt,gv),a in sorted(aggregates.items()):
        vals=a.pop('per_example_nll')
        a['corpus_ppl']=math.exp(a['nll_sum']/a['total_tokens']) if a['total_tokens'] else None
        a['median_sample_mean_nll']=statistics.median(vals) if vals else None
        groups.append({'mode':mode,'condition':condition,'group_type':gt,'group_value':gv,**a})
    summary={'status':'complete','split':'candidate_validation','groups':groups,
             'elapsed_seconds_including_load':time.perf_counter()-started,
             'model_path':cfg['model'],'model_file_sha256':model_files,
             'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,
             'python':platform.python_version(),'device':torch.cuda.get_device_name(0),'dtype':'bfloat16',
             'protocol_sha256':sha(PROTOCOL),'config_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
             'sources_sha256':manifest,'per_sample_sha256':sha(output_path),
             'limitations':['Exploratory development data; reference labels and reasons are not independently reviewed.',
                            'Perplexity measures model predictability, not human-likeness, correctness, or evidence quality.',
                            'Generated answers differ in length and format; base scorer shares their original foundation.',
                            'Generated-output PPL excludes EOS and does not diagnose truncation on its own.']}
    (DEST/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('PPL_COMPLETE',json.dumps({'path':str(DEST),'seconds':summary['elapsed_seconds_including_load']}),flush=True)


if __name__=='__main__': main()
