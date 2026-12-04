#!/usr/bin/env python3
"""Score the conservative Produce option-content diagnostic as outputs finish."""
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


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().rsplit(')', 1)[1].strip().split()[0] != 'Z'


def write_status(path, **values):
    values['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    queue = run / 'supplemental_queue'
    if queue.exists():
        raise FileExistsError(queue)
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    script = ROOT / 'experiments/06_functional_skill_composition/score_produce_choice_content.py'
    compare = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in (CONFIG, script, compare)}
    (queue / 'locked_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    main_pid = int(json.loads((run / 'run_control/generation_queue_launch.json').read_text(encoding='utf8'))['pid'])
    completed = []

    def execute(label, arguments):
        if any(sha(ROOT / rel) != digest for rel, digest in hashes.items()):
            raise ValueError('supplemental code or configuration changed')
        log = queue / (label + '.log')
        with log.open('xb') as stream:
            child = subprocess.Popen([sys.executable, '-u', *map(str, arguments)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            write_status(state, status=label, child_pid=child.pid, completed=completed)
            code = child.wait()
        if code:
            raise RuntimeError(f'{label} failed with exit code {code}; see {log.relative_to(ROOT)}')

    def comparisons(pairs):
        base = run / 'supplemental_evaluation/produce_option_content'
        for a, b in pairs:
            execute('compare_' + a + '_to_' + b, [compare, '--a', base / a, '--b', base / b,
                    '--bootstrap-replicates', '500', '--output-directory',
                    run / 'supplemental_comparisons/produce_option_content' / (a + '_to_' + b)])

    try:
        order = ('base', 'sft', 'skill', 'sft_skill', 'prompt', 'sft_prompt')
        if set(order) != set(cfg['conditions']):
            raise ValueError('unexpected condition set')
        for mode in order:
            target = run / 'generation' / mode / 'result.json'
            while True:
                if target.exists():
                    try:
                        ready = json.loads(target.read_text(encoding='utf8')).get('status') == 'complete'
                    except (OSError, ValueError):
                        ready = False
                    if ready:
                        break
                if any(sha(ROOT / rel) != digest for rel, digest in hashes.items()):
                    raise ValueError('supplemental code or configuration changed')
                main_state_path = run / 'generation_queue/status.json'
                main_state = json.loads(main_state_path.read_text(encoding='utf8')) if main_state_path.exists() else {}
                if main_state.get('status') == 'failed' or not alive(main_pid):
                    raise RuntimeError('main generation queue failed or exited before the expected result')
                write_status(state, status='waiting_for_generation', next_condition=mode, completed=completed)
                time.sleep(20)
            execute('score_' + mode, [script, '--mode', mode])
            completed.append(mode)
            if mode == 'sft_skill':
                comparisons((('base', 'skill'), ('sft', 'sft_skill'), ('base', 'sft'), ('skill', 'sft_skill')))
        comparisons((('base', 'prompt'), ('prompt', 'skill'), ('sft', 'sft_prompt'),
                     ('sft_prompt', 'sft_skill'), ('prompt', 'sft_prompt')))
        write_status(state, status='complete', completed=completed)
    except BaseException as exc:
        write_status(state, status='failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
