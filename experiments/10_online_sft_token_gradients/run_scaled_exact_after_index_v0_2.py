#!/usr/bin/env python3
"""Wait for capture/index, then run full-coordinate step-specific analysis."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

root=Path(__file__).resolve().parents[2]
control=root/'outputs/experiments/research_reset_v0_1/overlapping_span_scaled_v0_2_control'
upstream=control/'pipeline_status.json'
status=control/'analysis_pipeline_status.json'
script=root/'experiments/10_online_sft_token_gradients/analyze_scaled_exact_by_step_v0_2.py'
if status.exists(): raise FileExistsError('refusing to overwrite analysis queue status')


def report(obj):
    obj['updated_utc']=datetime.now(timezone.utc).isoformat()
    tmp=status.with_name(status.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,status)


try:
    while True:
        if not upstream.exists():
            raise FileNotFoundError('capture pipeline status missing')
        state=json.loads(upstream.read_text(encoding='utf8'))
        if state.get('status')=='failed':
            report({'status':'blocked','phase':'upstream_failed','upstream':state})
            raise SystemExit(1)
        if state.get('status')=='complete' and state.get('phase')=='index_complete':
            break
        report({'status':'waiting','phase':'capture_or_index','upstream_phase':state.get('phase'),'pid':os.getpid()})
        time.sleep(20)
    while True:
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                              capture_output=True,text=True,check=True)
        free_mib=int(result.stdout.strip().splitlines()[0])
        if free_mib>=int(15.5*1024): break
        report({'status':'waiting','phase':'gpu_memory','free_mib':free_mib,'pid':os.getpid()})
        time.sleep(20)
    report({'status':'running','phase':'original_space_by_step','pid':os.getpid(),
            'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()})
    result=subprocess.run([sys.executable,'-u',str(script)],cwd=root)
    if result.returncode:
        report({'status':'failed','phase':'original_space_by_step','exit_code':result.returncode})
        raise SystemExit(result.returncode)
    report({'status':'complete','phase':'original_space_by_step'})
except Exception as exc:
    report({'status':'failed','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
    raise
