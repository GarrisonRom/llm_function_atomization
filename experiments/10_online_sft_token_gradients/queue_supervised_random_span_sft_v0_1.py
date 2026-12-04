#!/usr/bin/env python3
"""Run the matched random-span control, then the paired cross-source evaluation."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/supervised_random_span_sft_v0_1.json'
SCRIPT = ROOT/'experiments/10_online_sft_token_gradients/supervised_random_span_sft_v0_1.py'


def atomic(path, value):
    tmp = path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    output = ROOT/cfg['output_directory']
    control = output.with_name(output.name+'_control')
    if output.exists() or control.exists():
        raise FileExistsError('refusing to overwrite output or control')
    control.mkdir(parents=True)
    status = control/'queue_status.json'
    started = time.monotonic()
    completed = []
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OPENBLAS_NUM_THREADS': '2',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'}
    jobs = [('prepare', [sys.executable, '-u', str(SCRIPT), 'prepare'])]
    jobs.extend((op+'__train', [sys.executable, '-u', str(SCRIPT), 'arm', '--operation', op])
                for op in cfg['operations'])
    jobs.append(('cross_prepare', [sys.executable, '-u', str(SCRIPT), 'cross_prepare']))
    jobs.extend((op+'__cross', [sys.executable, '-u', str(SCRIPT), 'cross_arm', '--operation', op])
                for op in cfg['operations'])
    try:
        for name, cmd in jobs:
            with (control/(name+'.log')).open('xb', buffering=0) as stream:
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT)
                atomic(status, {'status': 'running', 'current': name, 'child_pid': child.pid,
                                'completed': completed, 'total_jobs': len(jobs),
                                'elapsed_seconds': round(time.monotonic()-started, 1),
                                'updated_utc': datetime.now(timezone.utc).isoformat()})
                print('RANDOM_SPAN_QUEUE_START', name, child.pid, flush=True)
                code = child.wait()
            if code:
                raise RuntimeError('job failed: '+name+'; exit='+str(code))
            completed.append(name)
            print('RANDOM_SPAN_QUEUE_DONE', name, flush=True)
        atomic(status, {'status': 'complete', 'completed': completed, 'total_jobs': len(jobs),
                        'elapsed_seconds': round(time.monotonic()-started, 1),
                        'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('RANDOM_SPAN_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed_or_interrupted', 'completed': completed, 'error': str(exc),
                        'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)})
        raise


if __name__ == '__main__':
    main()
