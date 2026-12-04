#!/usr/bin/env python3
"""Run CPU-only review packaging and retry audits as generation results arrive."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().rsplit(')', 1)[1].strip().split()[0] != 'Z'
    except FileNotFoundError:
        return False


def state(path, **values):
    values['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    queue = run / 'detailed_review_queue_v0_1'
    queue.mkdir(parents=True, exist_ok=False)
    status = queue / 'status.json'
    main_pid = int(json.loads((run / 'run_control/generation_queue_launch.json').read_text(encoding='utf8'))['pid'])
    locked = [CONFIG, HERE / 'make_blinded_review.py', HERE / 'analyze_skill_retry.py',
              HERE / 'run_detailed_review_queue.py', run / 'review_selection_v0_1/selection.json',
              ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py',
              ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py']
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in locked}
    (queue / 'locked_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    completed = []
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false', 'CUDA_VISIBLE_DEVICES': ''})

    def check_hashes():
        if any(sha(ROOT / rel) != digest for rel, digest in hashes.items()):
            raise ValueError('locked detailed-review input changed')

    def wait_for(mode):
        result_path = run / 'generation' / mode / 'result.json'
        while True:
            check_hashes()
            if result_path.exists():
                try:
                    ready = json.loads(result_path.read_text(encoding='utf8')).get('status') == 'complete'
                except (OSError, ValueError):
                    ready = False
                if ready:
                    return
            main_state = json.loads((run / 'generation_queue/status.json').read_text(encoding='utf8'))
            if main_state.get('status') == 'failed' or not alive(main_pid):
                raise RuntimeError('generation queue stopped before ' + mode + ' completed')
            state(status, status='waiting', next_condition=mode, completed=completed)
            time.sleep(20)

    def execute(label, *args):
        check_hashes()
        with (queue / (label + '.log')).open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', *map(str, args)], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state(status, status=label, child_pid=child.pid, completed=completed)
            code = child.wait()
        if code:
            raise RuntimeError(label + ' failed; inspect its log')
        completed.append(label)

    try:
        for mode in ('skill', 'sft_skill'):
            wait_for(mode)
            execute('retry_' + mode, HERE / 'analyze_skill_retry.py', '--mode', mode)
        for mode in ('base', 'sft'):
            wait_for(mode)
        execute('assemble_blinded_review', HERE / 'make_blinded_review.py', 'assemble')
        state(status, status='complete', completed=completed)
    except BaseException as exc:
        state(status, status='failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
