#!/usr/bin/env python3
"""Score identical candidate-dev references under one intervention adapter."""
import argparse
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/scm_method_factorial_v0_1.json'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'
OPS=('produce','judge','choose','change')


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--condition',required=True);ap.add_argument('--seed',type=int,required=True)
 args=ap.parse_args();cfg=json.loads(CONFIG.read_text(encoding='utf8'))
 if args.condition not in cfg['conditions'] or args.seed not in cfg['seeds']:raise ValueError('unknown condition or seed')
 name=f'{args.condition}_seed{args.seed}';folder=DEST/'ppl'/name
 if folder.exists():raise FileExistsError(folder)
 result=DEST/'adapters'/name/'result.json'
 trained=json.loads(result.read_text(encoding='utf8'))
 if trained['status']!='complete' or trained['intervention_config_sha256']!=sha(CONFIG):raise ValueError('training metadata mismatch')
 data=ROOT/cfg['data_directory'];manifest=json.loads((data/'manifest.json').read_text(encoding='utf8'))
 records={}
 for op in OPS:
  p=data/f'{op}_candidate_validation.jsonl'
  if sha(p)!=manifest['files'][p.name]['sha256']:raise ValueError('validation hash mismatch')
  records[op]=[json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
 tok=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 base=AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'],local_files_only=True,
  torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
 model=PeftModel.from_pretrained(base,DEST/'adapters'/name/'adapter',is_trainable=False).eval()
 folder.mkdir(parents=True);groups=collections.defaultdict(lambda:{'n':0,'scored':0,'missing':0,'tokens':0,'nll_sum':0.0})
 started=time.perf_counter()
 with (folder/'per_sample.jsonl').open('x',encoding='utf8',newline='\n') as out:
  for op,rows in records.items():
   for row in rows:
    chat=tok.apply_chat_template([{'role':'user','content':row['instruction']}],tokenize=False,
          add_generation_prompt=True,enable_thinking=False)
    prefix=tok.encode(chat,add_special_tokens=False);target=tok.encode(row['target'],add_special_tokens=False)
    status='ok';nll=None
    if not target:status='empty_target'
    elif len(prefix)+len(target)>tok.model_max_length:status='context_overflow'
    else:
     x=torch.tensor([prefix+target],device='cuda',dtype=torch.long)
     with torch.inference_mode():
      logits=model(input_ids=x,use_cache=False).logits[0,len(prefix)-1:len(prefix)+len(target)-1,:].float()
      nll=float(F.cross_entropy(logits,torch.tensor(target,device='cuda'),reduction='sum').item())
     if not math.isfinite(nll):raise ValueError('non-finite PPL loss')
    out.write(json.dumps({'sample_id':row['sample_id'],'operation':op,'task_kind':row['task_kind'],
         'language':row['language'],'tokens':len(target),'nll_sum':nll,'status':status},ensure_ascii=False)+'\n')
    for kind,key in (('operation',op),('task',op+'/'+row['task_kind']),('language',op+'/'+row['language'])):
     g=groups[(kind,key)];g['n']+=1
     if status=='ok':g['scored']+=1;g['tokens']+=len(target);g['nll_sum']+=nll
     else:g['missing']+=1
   print('SCM_PPL',name,op,'done',flush=True)
 summary={'status':'complete','condition':name,'mode':'reference_answer_ppl','split':'candidate_validation',
          'groups':[{'group_type':kind,'group_value':key,**g,'corpus_ppl':math.exp(g['nll_sum']/g['tokens']) if g['tokens'] else None}
                    for (kind,key),g in sorted(groups.items())],
          'source_training_result_sha256':sha(result),'config_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
          'per_sample_sha256':sha(folder/'per_sample.jsonl'),'elapsed_seconds_excluding_load':time.perf_counter()-started,
          'limitations':['PPL measures predictability of the fixed reference, not correctness or human-likeness.',
                         'Token aggregation favors long templated responses; interpret by subtask.',
                         'ANLI labels and other references are not independently human verified.']}
 (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('SCM_PPL_COMPLETE',name,flush=True)


if __name__=='__main__':main()
