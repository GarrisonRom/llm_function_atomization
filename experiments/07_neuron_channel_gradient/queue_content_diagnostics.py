#!/usr/bin/env python3
"""Run CPU content diagnostics as matched incremental evaluations finish."""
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
SCRIPT = ROOT / 'experiments/07_neuron_channel_gradient/score_incremental_content_diagnostics_v0_2.py'
METHODS = ('base', 'skill', 'ordinary', 'cluster_weighted', 'stratified_shuffle', 'cluster_weighted_skill')


def atomic(path, obj):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    root = ROOT / cfg['run_directory']
    control = root / 'content_diagnostic_queue_v0_2'
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [('produce', 'reworded'), ('change', 'original'), ('change', 'reworded')]
    status = {'status': 'starting', 'completed': [], 'started_utc': datetime.now(timezone.utc).isoformat()}
    def record(**kwargs):
        status.update(kwargs)
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic(control / 'status.json', status)
    try:
        record()
        while jobs:
            op, view = jobs[0]
            out = root / 'supplemental_content_diagnostics_v0_2' / op / view
            source = root / 'incremental_evaluation' / op / view
            if (out / 'summary.json').exists():
                status['completed'].append({'operation': op, 'view': view, 'reused': True})
                jobs.pop(0)
                record(status='running', current=None)
                continue
            if out.exists() or out.with_name(out.name + '.partial').exists():
                raise RuntimeError('unfinished diagnostic preserved: ' + str(out))
            if all((source / name / 'summary.json').exists() for name in METHODS):
                label = op + '_' + view
                record(status='running', current=label)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                with (control / (label + '.log')).open('x', encoding='utf8') as stream:
                    p = subprocess.run([sys.executable, '-u', str(SCRIPT), '--operation', op, '--view', view],
                                       cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
                if p.returncode:
                    raise RuntimeError('content diagnostic failed: ' + label)
                status['completed'].append({'operation': op, 'view': view, 'reused': False})
                jobs.pop(0)
                record(status='running', current=None)
                continue
            inc = json.loads((root / 'incremental_queue/status.json').read_text(encoding='utf8'))
            if inc.get('status') in ('complete', 'failed_or_interrupted'):
                raise RuntimeError('incremental evaluation ended without all sources for ' + op + '/' + view)
            record(status='waiting_for_evaluation', current=op + '_' + view)
            time.sleep(20)
        record(status='complete', current=None)
        print('CONTENT_DIAGNOSTIC_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        record(status='failed_or_interrupted', message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
