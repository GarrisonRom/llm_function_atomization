#!/usr/bin/env python3
"""Repeat matched development comparisons with reworded task directives."""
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
COMPARISONS = (('prompt', 'base'), ('skill', 'prompt'), ('sft', 'base'), ('sft', 'prompt'),
               ('sft', 'skill'), ('sft_skill', 'skill'), ('sft_skill', 'sft_prompt'),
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


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
    for status in ('evaluation_queue/status.json', 'reference_ppl_queue/status.json'):
        path = base / status
        if not path.exists() or json.loads(path.read_text(encoding='utf8')).get('status') != 'complete':
            raise ValueError('previous evaluation or PPL is incomplete')
    queue = base / 'reworded_evaluation_queue_v1_1'
    if queue.exists() or (base / 'generation_reworded_v1_1').exists():
        raise FileExistsError('existing reworded outputs retained')
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})
    references = base / 'data/development_both_views.jsonl.gz'
    done = []
    try:
        for mode in MODES:
            while True:
                available = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                           capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
                if len(available) != 1:
                    raise ValueError('expected one GPU')
                available = int(available[0])
                if available >= cfg['gpu_min_free_gib'] * 1024:
                    break
                write(state, status='waiting_for_gpu_memory', mode=mode, completed=done, free_mib=available)
                time.sleep(30)
            log_path = queue / (mode + '_generation.log')
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'),
                       '--mode', mode, '--view', 'reworded']
            with log_path.open('xb') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                write(state, status='generating', mode=mode, completed=done, pid=child.pid,
                      log=str(log_path.relative_to(ROOT)), free_mib_at_launch=available)
                rc = child.wait()
            if rc:
                write(state, status='generation_failed', mode=mode, completed=done, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
            write(state, status='scoring', mode=mode, completed=done)
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'),
                       '--references', str(references), '--predictions', str(base / 'generation_reworded_v1_1' / mode / 'predictions.jsonl'),
                       '--output-directory', str(base / 'evaluation_reworded_v1_1' / mode)]
            log_path = queue / (mode + '_score.log')
            rc = run(command, log_path, env)
            if rc:
                write(state, status='scoring_failed', mode=mode, completed=done, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
            done.append(mode)
        comparisons = [(left, right, 'within_reworded') for left, right in COMPARISONS]
        comparisons += [(mode, mode, 'reworded_vs_original') for mode in MODES]
        for left, right, kind in comparisons:
            label = kind + '_' + left + '_vs_' + right
            write(state, status='comparing', comparison=label, completed=done)
            right_dir = 'evaluation_reworded_v1_1' if kind == 'within_reworded' else 'evaluation'
            command = [sys.executable, '-u', str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'),
                       '--a', str(base / 'evaluation_reworded_v1_1' / left), '--b', str(base / right_dir / right),
                       '--output-directory', str(base / 'comparisons_reworded_v1_1' / label)]
            log_path = queue / (label + '.log')
            rc = run(command, log_path, env)
            if rc:
                write(state, status='comparison_failed', comparison=label, completed=done, return_code=rc,
                      log=str(log_path.relative_to(ROOT)))
                return
        write(state, status='complete', completed=done)
    except BaseException as exc:
        write(state, status='queue_failed', completed=done, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
