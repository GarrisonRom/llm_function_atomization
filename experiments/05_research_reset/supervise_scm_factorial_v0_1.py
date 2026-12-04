#!/usr/bin/env python3
"""Sequentially run 2x2 training interventions over three matched seeds."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/scm_method_factorial_v0_1.json'
RUN=ROOT/'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1/run_control'
SCRIPTS={'train':'train_scm_factorial_v0_1.py','evaluate':'evaluate_scm_factorial_v0_1.py',
         'ppl':'evaluate_scm_reference_ppl_v0_1.py'}


def update(state):
 state['updated_utc']=datetime.now(timezone.utc).isoformat()
 tmp=RUN/'state.json.tmp';tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 os.replace(tmp,RUN/'state.json')


def main():
 RUN.mkdir(parents=True,exist_ok=False)
 cfg=json.loads(CONFIG.read_text(encoding='utf8'))
 base=['token_clip','sample_clip','token_no_clip','sample_no_clip']
 state={'status':'running','supervisor_pid':os.getpid(),'current':None,'completed':[],'failed':None,
        'planned_conditions':len(base)*len(cfg['seeds']),'planned_stages':len(base)*len(cfg['seeds'])*len(SCRIPTS)}
 update(state)
 for seed_index,seed in enumerate(cfg['seeds']):
  order=base[seed_index:]+base[:seed_index]
  for condition in order:
   label=f'{condition}_seed{seed}'
   for action,script in SCRIPTS.items():
    logfile=RUN/f'{label}_{action}.log'
    cmd=[sys.executable,str(ROOT/'experiments/05_research_reset'/script),'--condition',condition,'--seed',str(seed)]
    started=time.time()
    with logfile.open('x',encoding='utf8') as log:
     proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
     state['current']={'condition':condition,'seed':seed,'action':action,'pid':proc.pid,
                       'log':str(logfile),'started_utc':datetime.now(timezone.utc).isoformat()}
     update(state);code=proc.wait()
    rec={'condition':condition,'seed':seed,'action':action,'returncode':code,'elapsed_seconds':time.time()-started}
    if code:
     state.update({'status':'failed','current':None,'failed':rec});update(state)
     print('SCM_STAGE_FAILED',json.dumps(rec),flush=True);return code
    state['completed'].append(rec);state['current']=None;update(state)
    print('SCM_STAGE_COMPLETE',json.dumps(rec),flush=True)
 state['status']='complete';update(state);return 0


if __name__=='__main__':sys.exit(main())
