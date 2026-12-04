#!/usr/bin/env python3
"""Score code fence diagnostics as each condition completes."""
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
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].strip().split()[0] != 'Z'
    except FileNotFoundError:
        return False


def status(path, **values):
    values['updated_utc'] = datetime.now(timezone.utc).isoformat()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    queue = run / 'code_extended_queue_v0_1'
    queue.mkdir(parents=True, exist_ok=False)
    state = queue / 'status.json'
    pid = int(json.loads((run / 'run_control/generation_queue_launch.json').read_text(encoding='utf8'))['pid'])
    evaluator = HERE / 'score_code_extended_diagnostic.py'
    compare = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'
    locked = (CONFIG, evaluator, compare, Path(__file__), HERE / 'safe_code_verifier_v0_11.py',
              ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py',
              ROOT / 'scripts/safe_code_verifier_v0_10.py')
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in locked}
    (queue / 'locked_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    completed = []

    def check():
        if any(sha(ROOT / rel) != digest for rel, digest in hashes.items()):
            raise ValueError('a locked code-diagnostic input changed')

    def execute(name, *arguments):
        check()
        with (queue / (name + '.log')).open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', *map(str, arguments)], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            status(state, status=name, child_pid=child.pid, completed=completed)
            code = child.wait()
        if code:
            raise RuntimeError(name + ' failed; inspect its log')

    def pairs(values):
        base = run / 'supplemental_evaluation/code_extended_diagnostic'
        for a, b in values:
            execute('compare_' + a + '_to_' + b, compare, '--a', base / a, '--b', base / b,
                    '--bootstrap-replicates', '500', '--output-directory',
                    run / 'supplemental_comparisons/code_extended_diagnostic' / (a + '_to_' + b))

    try:
        order = ('base', 'sft', 'skill', 'sft_skill', 'prompt', 'sft_prompt')
        if set(order) != set(cfg['conditions']):
            raise ValueError('condition set changed')
        for mode in order:
            target = run / 'generation' / mode / 'result.json'
            while True:
                check()
                if target.exists():
                    try:
                        ready = json.loads(target.read_text(encoding='utf8')).get('status') == 'complete'
                    except (OSError, ValueError):
                        ready = False
                    if ready:
                        break
                main = json.loads((run / 'generation_queue/status.json').read_text(encoding='utf8'))
                if main.get('status') == 'failed' or not alive(pid):
                    raise RuntimeError('generation queue stopped before ' + mode + ' completed')
                status(state, status='waiting', next_condition=mode, completed=completed)
                time.sleep(20)
            execute('score_' + mode, evaluator, '--mode', mode)
            completed.append(mode)
            if mode == 'sft_skill':
                pairs((('base', 'skill'), ('sft', 'sft_skill'), ('base', 'sft'), ('skill', 'sft_skill')))
        pairs((('base', 'prompt'), ('prompt', 'skill'), ('sft', 'sft_prompt'),
               ('sft_prompt', 'sft_skill'), ('prompt', 'sft_prompt')))
        status(state, status='complete', completed=completed)
    except BaseException as exc:
        status(state, status='failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
