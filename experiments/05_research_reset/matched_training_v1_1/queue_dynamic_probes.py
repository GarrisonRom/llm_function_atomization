#!/usr/bin/env python3
"""Sequentially run bounded-memory checkpoint probes and their calibration."""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'


def write(path, **values):
    values['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def free_mib():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
    if len(result) != 1:
        raise ValueError('expected one GPU')
    return int(result[0])


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    ordinary = ROOT / cfg['output_directory']
    status_path = ordinary / 'queue/status.json'
    if not status_path.exists() or json.loads(status_path.read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('ordinary queue not complete')
    base = ordinary.parent / 'dynamic_probes'
    queue = base / 'queue'
    if queue.exists() or any((base / op).exists() for op in cfg['operations']):
        raise FileExistsError('existing probe output preserved')
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})
    done = []
    try:
        for op in cfg['operations']:
            while True:
                available = free_mib()
                if available >= cfg['gpu_min_free_gib'] * 1024:
                    break
                write(state, status='waiting_for_gpu_memory', completed=done, operation=op, free_mib=available)
                time.sleep(30)
            log_path = queue / (op + '.log')
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/observe_checkpoints.py'),
                       '--operation', op]
            with log_path.open('xb') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                write(state, status='observing', operation=op, completed=done, pid=child.pid,
                      free_mib_at_launch=available, log=str(log_path.relative_to(ROOT)))
                rc = child.wait()
            if rc:
                write(state, status='probe_failed', operation=op, completed=done, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
            done.append(op)
        write(state, status='analyzing', completed=done)
        log_path = queue / 'analysis.log'
        command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/analyze_checkpoints.py')]
        with log_path.open('xb') as log:
            rc = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        write(state, status='complete' if rc == 0 else 'analysis_failed', completed=done, return_code=rc,
              log=str(log_path.relative_to(ROOT)))
    except BaseException as exc:
        write(state, status='queue_failed', completed=done, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
