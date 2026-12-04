#!/usr/bin/env python3
"""Prepare the natural-source dev set and evaluate after the SFT queue finishes."""
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/training/supervised_guided_cross_source_v0_1.json'
SCRIPT=ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_cross_source_v0_1.py'


def atomic(path,obj):
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    os.replace(tmp,path)


def read(path): return json.loads(path.read_text(encoding='utf8'))


def main():
    cfg=read(CONFIG); output=ROOT/cfg['output_directory']; control=output.with_name(output.name+'_control')
    if output.exists() or control.exists(): raise FileExistsError('cross-source output already exists')
    control.mkdir(parents=True); status=control/'queue_status.json'; start=time.monotonic(); done=[]
    env={**os.environ,'PYTHONUNBUFFERED':'1','OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2',
         'MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
    def job(name,cmd):
        with (control/(name+'.log')).open('xb',buffering=0) as stream:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            atomic(status,{'status':'running','current':name,'child_pid':child.pid,'completed':done,
                           'elapsed_seconds':round(time.monotonic()-start,1)})
            code=child.wait()
        if code: raise RuntimeError('cross-source job failed: '+name+'; exit='+str(code))
        done.append(name)
        print('CROSS_QUEUE_DONE',name,flush=True)
    try:
        job('prepare',[sys.executable,'-u',str(SCRIPT),'prepare'])
        primary=ROOT/cfg['primary_control_directory']/'queue_status.json'
        while True:
            if not primary.exists(): raise ValueError('primary queue status missing')
            state=read(primary)
            if state['status']=='complete': break
            if state['status']!='running': raise RuntimeError('primary queue is not running: '+state['status'])
            atomic(status,{'status':'waiting_for_primary','completed':done,'primary_current':state.get('current'),
                           'primary_completed':len(state.get('completed',[])),
                           'elapsed_seconds':round(time.monotonic()-start,1),
                           'updated_utc':datetime.now(timezone.utc).isoformat()})
            time.sleep(15)
        for op in cfg['operations']:
            for name in cfg['arms']:
                job(op+'__'+name,[sys.executable,'-u',str(SCRIPT),'arm','--operation',op,'--arm',name])
        job('summary',[sys.executable,'-u',str(SCRIPT),'summary'])
        atomic(status,{'status':'complete','completed':done,'elapsed_seconds':round(time.monotonic()-start,1)})
        print('CROSS_QUEUE_COMPLETE',flush=True)
    except BaseException as exc:
        atomic(status,{'status':'failed_or_interrupted','completed':done,'error':str(exc),
                       'traceback':traceback.format_exc(),'elapsed_seconds':round(time.monotonic()-start,1)})
        raise


if __name__=='__main__': main()
