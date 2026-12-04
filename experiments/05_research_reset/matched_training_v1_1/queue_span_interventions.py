#!/usr/bin/env python3
"""Sequential matched span vs random-mask training after ordinary baselines."""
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
OPS = ('judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, **data):
    data['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def free_mib():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
    if len(result) != 1:
        raise ValueError('expected one GPU')
    return int(result[0])


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
    probe = base / 'dynamic_probes/queue/status.json'
    if not probe.exists() or json.loads(probe.read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('dynamic probes are not complete')
    analysis = json.loads((base / 'dynamic_probes/analysis_v1_1/summary.json').read_text(encoding='utf8'))
    if any(analysis['calibration'][op]['roles']['status'] != 'p95_error_at_most_0.05' for op in OPS):
        raise ValueError('dynamic role sketches failed calibration')
    dest = base / 'span_interventions_v1_1'
    if dest.exists():
        raise FileExistsError(dest)
    queue = dest / 'queue'; queue.mkdir(parents=True)
    state, completed = queue / 'status.json', []
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})
    try:
        for op in OPS:
            for condition in ('focus', 'random'):
                while True:
                    available = free_mib()
                    if available >= cfg['gpu_min_free_gib'] * 1024:
                        break
                    write(state, status='waiting_for_gpu_memory', operation=op, condition=condition,
                          completed=completed, free_mib=available)
                    time.sleep(30)
                label = condition + '_' + op
                log_path = queue / (label + '.log')
                command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/train_span_weighted.py'),
                           '--operation', op, '--condition', condition]
                with log_path.open('xb') as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT)
                    write(state, status='training', operation=op, condition=condition, completed=completed,
                          pid=child.pid, log=str(log_path.relative_to(ROOT)), free_mib_at_launch=available)
                    rc = child.wait()
                if rc:
                    write(state, status='training_failed', operation=op, condition=condition, completed=completed,
                          return_code=rc, log=str(log_path.relative_to(ROOT)))
                    return
                write(state, status='auditing', operation=op, condition=condition, completed=completed)
                folder = dest / condition / op
                command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/audit_training_telemetry.py'),
                           '--operation', op, '--run-directory', str(folder)]
                log_path = queue / (label + '_audit.log')
                with log_path.open('xb') as log:
                    rc = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT).returncode
                if rc:
                    write(state, status='audit_failed', operation=op, condition=condition, completed=completed,
                          return_code=rc, log=str(log_path.relative_to(ROOT)))
                    return
                baseline = json.loads((base / 'ordinary' / op / 'result.json').read_text(encoding='utf8'))
                candidate = json.loads((folder / 'result.json').read_text(encoding='utf8'))
                for key in ('seed', 'train_samples', 'examples_seen', 'optimizer_steps', 'target_tokens_seen',
                            'training_order_sha256', 'data_sha256', 'config_sha256'):
                    if baseline[key] != candidate[key]:
                        raise ValueError('baseline and intervention do not match: ' + label + '/' + key)
                initial = 'checkpoints/step_0000/adapter/adapter_model.safetensors'
                baseline_initial = base / 'ordinary' / op / initial
                candidate_initial = folder / initial
                if sha(baseline_initial) != sha(candidate_initial):
                    raise ValueError('initial adapter weights differ: ' + label)
                if baseline['coordinate_sha256'] != candidate['coordinate_sha256']:
                    raise ValueError('adapter coordinates differ: ' + label)
                completed.append(label)
        write(state, status='complete', completed=completed)
    except BaseException as exc:
        write(state, status='queue_failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
