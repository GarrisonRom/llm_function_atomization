#!/usr/bin/env python3
"""Run matched reference PPL after comparison, subject to shared-GPU limits."""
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


def write(path, **data):
    data['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
    previous = base / 'evaluation_queue/status.json'
    if not previous.exists() or json.loads(previous.read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('candidate evaluation has not completed')
    queue = base / 'reference_ppl_queue'
    if queue.exists() or (base / 'reference_ppl_v1_1').exists():
        raise FileExistsError('existing PPL queue or results preserved')
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    try:
        while True:
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
            if len(result) != 1:
                raise ValueError('expected one GPU')
            available = int(result[0])
            if available >= cfg['gpu_min_free_gib'] * 1024:
                break
            write(state, status='waiting_for_gpu_memory', free_mib=available)
            time.sleep(30)
        env = dict(os.environ)
        env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                    'TOKENIZERS_PARALLELISM': 'false'})
        log_path = queue / 'reference_ppl.log'
        command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/evaluate_reference_ppl.py')]
        with log_path.open('xb') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            write(state, status='scoring', pid=child.pid, free_mib_at_launch=available,
                  log=str(log_path.relative_to(ROOT)))
            rc = child.wait()
        result_path = base / 'reference_ppl_v1_1/summary.json'
        result = json.loads(result_path.read_text(encoding='utf8')) if result_path.exists() else None
        if rc or result is None or result.get('status') != 'complete':
            write(state, status='scoring_failed', return_code=rc, result=result,
                  log=str(log_path.relative_to(ROOT)))
            return
        write(state, status='complete', records=result['records'], log=str(log_path.relative_to(ROOT)))
    except BaseException as exc:
        write(state, status='queue_failed', error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
