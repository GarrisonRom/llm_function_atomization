#!/usr/bin/env python3
"""Analyze each operation's completed training trajectories as they arrive."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
SCRIPT = ROOT / 'experiments/07_neuron_channel_gradient/analyze_completed_operation.py'


def atomic(path, obj):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    root = ROOT / cfg['run_directory']
    control = root / 'training_trajectory_queue_v0_1'
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = list(cfg['operations'])
    status = {'status': 'starting', 'completed': [], 'started_utc': datetime.now(timezone.utc).isoformat()}
    def record(**kw):
        status.update(kw)
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic(control / 'status.json', status)
    try:
        record()
        while jobs:
            op = jobs[0]
            dest = root / 'incremental_analysis' / op / 'training_trajectory'
            if (dest / 'summary.json').exists():
                result = json.loads((dest / 'summary.json').read_text(encoding='utf8'))
                if result.get('status') != 'complete_exploratory':
                    raise RuntimeError('invalid existing trajectory summary')
                status['completed'].append({'operation': op, 'reused': True})
                jobs.pop(0)
                record(status='running', current=None)
                continue
            if dest.exists() or dest.with_name(dest.name + '.partial').exists():
                raise RuntimeError('unfinished analysis preserved: ' + str(dest))
            paths = [root / 'training' / name / op / 'result.json' for name in cfg['conditions']]
            if all(path.exists() and json.loads(path.read_text(encoding='utf8')).get('status') == 'complete' for path in paths):
                record(status='running', current=op)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                with (control / (op + '.log')).open('x', encoding='utf8') as stream:
                    result = subprocess.run([sys.executable, '-u', str(SCRIPT), '--operation', op],
                                            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
                if result.returncode:
                    raise RuntimeError('trajectory analysis failed: ' + op)
                status['completed'].append({'operation': op, 'reused': False})
                jobs.pop(0)
                record(status='running', current=None)
                continue
            training = json.loads((root / 'queue/status.json').read_text(encoding='utf8'))
            launch = json.loads((root / 'run_control/training_launch.json').read_text(encoding='utf8'))
            pid = Path('/proc') / str(launch['pid']) / 'stat'
            alive = pid.exists() and pid.read_text(encoding='utf8').split(') ', 1)[1].split()[0] != 'Z'
            if training.get('status') == 'failed_or_interrupted' or not alive:
                raise RuntimeError('training ended before results for ' + op)
            record(status='waiting_for_training', current=op)
            time.sleep(20)
        record(status='complete', current=None)
        print('TRAJECTORY_ANALYSIS_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        record(status='failed_or_interrupted', message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
