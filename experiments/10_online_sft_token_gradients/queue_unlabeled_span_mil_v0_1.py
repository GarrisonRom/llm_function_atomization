#!/usr/bin/env python3
"""Run label-free indexing and cluster fitting with persistent status."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/experiments/research_reset_v0_1'
CONTROL = BASE/'unlabeled_span_mil_v0_1_control'
SCRIPTS = ROOT/'experiments/10_online_sft_token_gradients'


def atomic(path, obj):
    tmp = path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def main():
    if CONTROL.exists() or (BASE/'unlabeled_span_mil_v0_1').exists():
        raise FileExistsError('refusing to overwrite output or control')
    CONTROL.mkdir(parents=True)
    status = CONTROL/'queue_status.json'
    jobs = [('blind_index', SCRIPTS/'prepare_blind_span_index_v0_1.py'),
            ('unlabeled_clustering', SCRIPTS/'cluster_blind_sft_spans_v0_1.py')]
    env = {**os.environ, 'PYTHONUNBUFFERED':'1', 'OPENBLAS_NUM_THREADS':'2',
           'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2'}
    done = []
    start = time.monotonic()
    try:
        for name, script in jobs:
            with (CONTROL/(name+'.log')).open('xb', buffering=0) as log:
                child = subprocess.Popen([sys.executable, '-u', str(script)], cwd=ROOT, env=env,
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                atomic(status, {'status':'running', 'current':name, 'child_pid':child.pid,
                                'completed':done, 'total_jobs':len(jobs),
                                'elapsed_seconds':round(time.monotonic()-start,1),
                                'updated_utc':datetime.now(timezone.utc).isoformat()})
                print('UNLABELED_QUEUE_START', name, child.pid, flush=True)
                code = child.wait()
            if code:
                raise RuntimeError('job failed: '+name+' exit='+str(code))
            done.append(name)
            print('UNLABELED_QUEUE_DONE', name, flush=True)
        atomic(status, {'status':'complete', 'completed':done, 'total_jobs':len(jobs),
                        'elapsed_seconds':round(time.monotonic()-start,1),
                        'updated_utc':datetime.now(timezone.utc).isoformat()})
        print('UNLABELED_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        atomic(status, {'status':'failed_or_interrupted', 'completed':done, 'error':str(exc),
                        'traceback':traceback.format_exc(), 'elapsed_seconds':round(time.monotonic()-start,1)})
        raise


if __name__ == '__main__':
    main()
