#!/usr/bin/env python3
"""Run development generation and paired comparisons after training/probes."""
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
MODES = ('base', 'prompt', 'skill', 'sft', 'sft_prompt', 'sft_skill', 'span_focus', 'span_random')
COMPARISONS = (('prompt', 'base'), ('skill', 'prompt'), ('sft', 'base'),
               ('sft', 'prompt'), ('sft', 'skill'), ('sft_skill', 'skill'), ('sft_skill', 'sft_prompt'),
               ('span_focus', 'span_random'), ('span_focus', 'sft'), ('span_random', 'sft'),
               ('span_focus', 'skill'), ('span_focus', 'prompt'))


def write(path, **values):
    values['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def run(command, log_path, env):
    with log_path.open('xb') as log:
        return subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def free_mib():
    values = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
    if len(values) != 1:
        raise ValueError('expected one GPU')
    return int(values[0])


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
    for path in (base / 'ordinary/queue/status.json', base / 'dynamic_probes/queue/status.json',
                 base / 'span_interventions_v1_1/queue/status.json'):
        if not path.exists() or json.loads(path.read_text(encoding='utf8')).get('status') != 'complete':
            raise ValueError('training or dynamic probe queue incomplete')
    queue = base / 'evaluation_queue'
    if queue.exists() or any((base / 'generation' / mode).exists() for mode in MODES):
        raise FileExistsError('existing evaluation output preserved')
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})
    completed = []
    references = base / 'data/development_both_views.jsonl.gz'
    try:
        for mode in MODES:
            while True:
                available = free_mib()
                if available >= cfg['gpu_min_free_gib'] * 1024:
                    break
                write(state, status='waiting_for_gpu_memory', mode=mode, completed=completed, free_mib=available)
                time.sleep(30)
            log_path = queue / (mode + '_generation.log')
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'),
                       '--mode', mode]
            with log_path.open('xb') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                write(state, status='generating', mode=mode, completed=completed, pid=child.pid,
                      log=str(log_path.relative_to(ROOT)), free_mib_at_launch=available)
                rc = child.wait()
            if rc:
                write(state, status='generation_failed', mode=mode, completed=completed, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
            write(state, status='scoring', mode=mode, completed=completed)
            predictions = base / 'generation' / mode / 'predictions.jsonl'
            output = base / 'evaluation' / mode
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'),
                       '--references', str(references), '--predictions', str(predictions), '--output-directory', str(output)]
            log_path = queue / (mode + '_score.log')
            rc = run(command, log_path, env)
            if rc:
                write(state, status='scoring_failed', mode=mode, completed=completed, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
            completed.append(mode)
        for left, right in COMPARISONS:
            label = left + '_vs_' + right
            write(state, status='comparing', comparison=label, completed=completed)
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'),
                       '--a', str(base / 'evaluation' / left), '--b', str(base / 'evaluation' / right),
                       '--output-directory', str(base / 'comparisons' / label)]
            log_path = queue / (label + '.log')
            rc = run(command, log_path, env)
            if rc:
                write(state, status='comparison_failed', comparison=label, completed=completed, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
        write(state, status='complete', completed=completed)
    except BaseException as exc:
        write(state, status='queue_failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
