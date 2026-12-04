#!/usr/bin/env python3
"""Run the four bounded-memory ordinary SFT jobs sequentially.

Never launches a second project GPU job until the prior matched observation has
finished, checks free memory before each child, and stops on the first failure.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'


def status(path, **values):
    values['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def free_mib():
    command = ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits']
    output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    lines = output.splitlines()
    if len(lines) != 1:
        raise ValueError('expected exactly one GPU')
    return int(lines[0].strip())


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    counter = ROOT / 'outputs/experiments/research_reset_v0_1/matched_gradient_observation_v1_1/counterbalanced_observation_v1_1/gradients/manifest.json'
    if not counter.is_file() or json.loads(counter.read_text(encoding='utf8')).get('status') != 'complete_unreviewed_counterbalanced_gradient_observation':
        raise ValueError('counterbalanced gradient job is not complete')
    base = ROOT / cfg['output_directory']
    queue = base / 'queue'
    if queue.exists() or any((base / op).exists() for op in cfg['operations']):
        raise FileExistsError('training or queue output already exists')
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    locked_files = [ROOT / 'experiments/05_research_reset/matched_training_v1_1/train_ordinary.py',
                    ROOT / 'experiments/05_research_reset/matched_training_v1_1/audit_training_telemetry.py', CONFIG]
    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in locked_files}
    locked_hashes = hashes()
    (queue / 'locked_hashes.json').write_text(json.dumps(locked_hashes, indent=2) + '\n', encoding='utf8')
    completed = []
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})
    try:
        for op in cfg['operations']:
            if hashes() != locked_hashes:
                raise ValueError('locked training script, audit script or config changed during queue')
            while True:
                available = free_mib()
                if available >= cfg['gpu_min_free_gib'] * 1024:
                    break
                status(state, status='waiting_for_gpu_memory', operation=op, completed=completed,
                       free_mib=available, required_mib=cfg['gpu_min_free_gib'] * 1024)
                time.sleep(30)
            log_path = queue / (op + '.log')
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/train_ordinary.py'),
                       '--operation', op]
            with log_path.open('xb') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                status(state, status='training', operation=op, completed=completed, pid=child.pid,
                       free_mib_at_launch=available, log=str(log_path.relative_to(ROOT)))
                return_code = child.wait()
            if return_code != 0:
                status(state, status='training_failed', operation=op, completed=completed,
                       return_code=return_code, log=str(log_path.relative_to(ROOT)))
                return
            audit_log = queue / (op + '_audit.log')
            audit_command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/audit_training_telemetry.py'),
                             '--operation', op]
            status(state, status='auditing', operation=op, completed=completed)
            with audit_log.open('xb') as log:
                audit = subprocess.run(audit_command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            if audit.returncode != 0:
                status(state, status='audit_failed', operation=op, completed=completed,
                       return_code=audit.returncode, log=str(audit_log.relative_to(ROOT)))
                return
            completed.append(op)
        status(state, status='complete', completed=completed)
    except BaseException as exc:
        status(state, status='queue_failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
