#!/usr/bin/env python3
"""Evaluate finished specialists incrementally while later training continues."""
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
CODE = ROOT / 'experiments/07_neuron_channel_gradient'


def atomic(path, payload):
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('x', encoding='utf8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temporary, path)


def alive(pid):
    path = Path('/proc') / str(pid) / 'stat'
    try:
        return path.read_text(encoding='utf8').split(') ', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, IndexError):
        return False


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    control = run / 'incremental_queue'
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'status': 'starting', 'started_utc': datetime.now(timezone.utc).isoformat(), 'completed': []}
    methods = ('base', 'skill', 'ordinary', 'cluster_weighted', 'stratified_shuffle', 'cluster_weighted_skill')
    jobs = [(op, view, method) for op in cfg['operations'] for view in ('original', 'reworded') for method in methods]
    total = len(jobs)
    started = time.monotonic()

    def record(**kwargs):
        status.update(kwargs)
        status['elapsed_seconds'] = round(time.monotonic() - started, 2)
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        status['total'] = total
        atomic(control / 'status.json', status)

    def command(label, command):
        log = control / (label + '.log')
        if log.exists():
            raise FileExistsError('existing job log: ' + str(log))
        record(status='running', current=label)
        env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
        with log.open('x', encoding='utf8') as stream:
            child = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if child.returncode:
            raise RuntimeError(f'{label} failed (exit {child.returncode}); see {log}')

    try:
        record()
        while jobs:
            chosen = None
            for op, view, method in jobs:
                folder = run / 'incremental_evaluation' / op / view / method
                if (folder / 'summary.json').exists():
                    value = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
                    if value.get('status') != 'complete_exploratory':
                        raise RuntimeError('invalid existing evaluation')
                    chosen = (op, view, method, True)
                    break
                if folder.exists():
                    raise RuntimeError('incomplete evaluation preserved: ' + str(folder))
                needed = 'cluster_weighted' if method == 'cluster_weighted_skill' else method
                if needed in ('base', 'skill') or (run / 'training' / needed / op / 'result.json').exists():
                    if needed not in ('base', 'skill'):
                        gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                             capture_output=True, text=True, check=True)
                        values = [int(v.strip()) / 1024 for v in gpu.stdout.splitlines() if v.strip()]
                        if len(values) != 1:
                            raise RuntimeError('expected one GPU')
                        if values[0] < 15.0:
                            continue
                    chosen = (op, view, method, False)
                    break
            if chosen is None:
                train_status = json.loads((run / 'queue/status.json').read_text(encoding='utf8'))
                if train_status.get('status') == 'failed_or_interrupted':
                    raise RuntimeError('training failed before all adapters were evaluated')
                launch = json.loads((run / 'run_control/training_launch.json').read_text(encoding='utf8'))
                if train_status.get('status') != 'training_complete' and not alive(launch['pid']):
                    raise RuntimeError('training process exited prematurely')
                record(status='waiting_for_adapter_or_gpu', current=None)
                time.sleep(20)
                continue
            op, view, method, exists = chosen
            if not exists:
                label = f'{op}_{view}_{method}'
                command(label, [sys.executable, '-u', str(CODE / 'evaluate_completed_operation.py'),
                                '--operation', op, '--view', view, '--condition', method])
            summary_log = control / f'summary_{op}_{view}.log'
            env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
            with summary_log.open('a', encoding='utf8') as stream:
                completed = subprocess.run([sys.executable, '-u', str(CODE / 'summarize_incremental_evaluation.py'),
                      '--operation', op, '--view', view], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                raise RuntimeError('incremental paired summary failed; see ' + str(summary_log))
            jobs.remove((op, view, method))
            status['completed'].append({'operation': op, 'view': view, 'condition': method, 'reused_existing': exists})
            record(status='running', current=None)
        record(status='complete', current=None)
        print('INCREMENTAL_QUEUE_COMPLETE', len(status['completed']), flush=True)
    except BaseException as exc:
        record(status='failed_or_interrupted', type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
