#!/usr/bin/env python3
"""Run all cluster-guided specialist training conditions sequentially."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
TRAIN = ROOT / 'experiments/07_neuron_channel_gradient/train_cluster_guided_sft.py'


def atomic(path, obj):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def wait_for_memory(minimum, status):
    while True:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True)
        values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        if len(values) != 1:
            raise RuntimeError('expected one GPU')
        free = values[0] / 1024
        if free >= minimum:
            return
        status.update({'status': 'waiting_for_gpu_memory', 'gpu_free_gib': round(free, 3),
                       'updated_utc': datetime.now(timezone.utc).isoformat()})
        atomic(status['status_path'], {k: v for k, v in status.items() if k != 'status_path'})
        time.sleep(30)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan/summary.json').read_text(encoding='utf8'))
    if plan.get('status') != 'complete':
        raise ValueError('missing completed plan')
    control = run / 'queue'
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'status': 'starting', 'completed': [], 'total': len(cfg['operations']) * len(cfg['conditions']),
              'status_path': control / 'status.json'}
    started = time.monotonic()
    try:
        for op in cfg['operations']:
            for condition in cfg['conditions']:
                folder = run / 'training' / condition / op
                result_path = folder / 'result.json'
                if result_path.exists():
                    result = json.loads(result_path.read_text(encoding='utf8'))
                    if result.get('status') != 'complete' or result.get('condition') != condition or result.get('operation') != op:
                        raise ValueError('invalid existing result: ' + str(folder))
                else:
                    if folder.exists():
                        raise RuntimeError('incomplete prior output preserved: ' + str(folder))
                    wait_for_memory(cfg['gpu_min_free_gib'], status)
                    status.update({'status': 'running', 'condition': condition, 'operation': op,
                                   'updated_utc': datetime.now(timezone.utc).isoformat()})
                    atomic(control / 'status.json', {k: v for k, v in status.items() if k != 'status_path'})
                    logfile = control / f'train_{condition}_{op}.log'
                    if logfile.exists():
                        raise FileExistsError(logfile)
                    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
                    with logfile.open('x', encoding='utf8') as stream:
                        child = subprocess.run([sys.executable, '-u', str(TRAIN), '--condition', condition,
                                                '--operation', op], cwd=ROOT, env=env, stdout=stream,
                                               stderr=subprocess.STDOUT, check=False)
                    if child.returncode != 0:
                        raise RuntimeError(f'training failed: {condition}/{op} exit {child.returncode}; see {logfile}')
                    result = json.loads(result_path.read_text(encoding='utf8'))
                    if result.get('status') != 'complete':
                        raise RuntimeError('training did not report completion')
                status['completed'].append({'operation': op, 'condition': condition,
                                             'seconds': result['train_seconds'], 'steps': result['optimizer_steps']})
                status.update({'elapsed_seconds': round(time.monotonic() - started, 2),
                               'updated_utc': datetime.now(timezone.utc).isoformat()})
                atomic(control / 'status.json', {k: v for k, v in status.items() if k != 'status_path'})
            results = [json.loads((run / 'training' / c / op / 'result.json').read_text(encoding='utf8'))
                       for c in cfg['conditions']]
            for key in ('train_samples', 'examples_seen', 'optimizer_steps', 'target_tokens_seen',
                        'training_order_sha256', 'data_sha256', 'initial_adapter_sha256', 'coordinate_sha256'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError('between-condition training mismatch: ' + op + '/' + key)
            print('CLUSTER_SFT_OPERATION_COMPLETE', op, flush=True)
        status.update({'status': 'training_complete', 'elapsed_seconds': round(time.monotonic() - started, 2),
                       'updated_utc': datetime.now(timezone.utc).isoformat()})
        atomic(control / 'status.json', {k: v for k, v in status.items() if k != 'status_path'})
        print('CLUSTER_SFT_QUEUE_COMPLETE', len(status['completed']), flush=True)
    except BaseException as exc:
        status.update({'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                       'traceback': traceback.format_exc(), 'updated_utc': datetime.now(timezone.utc).isoformat()})
        atomic(control / 'status.json', {k: v for k, v in status.items() if k != 'status_path'})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
