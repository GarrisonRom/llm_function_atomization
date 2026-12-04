#!/usr/bin/env python3
"""Run the agreed six-condition paired evaluation after Judge training."""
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


def status(path, **values):
    values['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    if not path.exists():
        return False
    # comm is parenthesized and may contain spaces.
    return path.read_text().rsplit(')', 1)[1].strip().split()[0] != 'Z'


def free_mib():
    proc = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                          text=True, capture_output=True, check=True, timeout=10)
    lines = proc.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError('expected exactly one GPU')
    return int(lines[0])


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    queue = run / 'generation_queue'
    if queue.exists():
        raise FileExistsError(queue)
    queue.mkdir(parents=True)
    state = queue / 'status.json'
    code_dir = ROOT / 'experiments/06_functional_skill_composition'
    evaluator = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
    comparer = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'
    locked = [CONFIG, code_dir / 'generate_condition.py', code_dir / 'audit_judge_training.py',
              code_dir / 'analyze_interactions.py', evaluator, comparer,
              ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py',
              ROOT / 'experiments/05_research_reset/matched_training_v1_1/audit_training_telemetry.py']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in locked}
    (queue / 'locked_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    completed = []
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})

    def check_hashes():
        if any(sha(ROOT / rel) != digest for rel, digest in hashes.items()):
            raise ValueError('a locked code or configuration file changed during the queue')

    def execute(label, arguments):
        check_hashes()
        log = queue / (label + '.log')
        with log.open('xb') as stream:
            child = subprocess.Popen([sys.executable, '-u', *map(str, arguments)], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status(state, status=label, child_pid=child.pid, completed=completed, log=str(log.relative_to(ROOT)))
            result = child.wait()
        if result:
            raise RuntimeError(f'{label} failed with exit code {result}; see {log.relative_to(ROOT)}')

    try:
        preflight = json.loads((run / 'generation_preflight/summary.json').read_text(encoding='utf8'))
        if (preflight.get('status') != 'passed'
                or preflight.get('corrected_development_sha256') != sha(ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz')
                or preflight.get('generator_core_sha256') != sha(ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py')):
            raise ValueError('generation preflight missing, failed, or stale')
        launch = json.loads((run / 'run_control/train_launch.json').read_text(encoding='utf8'))
        pid = int(launch['pid'])
        result = run / 'ordinary/judge/result.json'
        failure = run / 'ordinary/judge/failure.json'
        while not result.exists():
            check_hashes()
            if failure.exists() or not alive(pid):
                raise RuntimeError('corrected Judge training failed or exited without a completed result')
            status(state, status='waiting_for_judge_training', training_pid=pid, completed=completed)
            time.sleep(20)
        if json.loads(result.read_text(encoding='utf8')).get('status') != 'complete':
            raise ValueError('corrected Judge training result is incomplete')
        execute('audit_judge', [code_dir / 'audit_judge_training.py'])
        # The 2 x 2 core is completed first; guidance-only controls follow.
        order = ('base', 'sft', 'skill', 'sft_skill', 'prompt', 'sft_prompt')
        if set(order) != set(cfg['conditions']):
            raise ValueError('unexpected condition set')
        references = ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz'
        for mode in order:
            check_hashes()
            while True:
                available = free_mib()
                if available >= cfg['gpu_min_free_gib'] * 1024:
                    break
                status(state, status='waiting_for_gpu_memory', next_condition=mode, free_mib=available,
                       required_mib=cfg['gpu_min_free_gib'] * 1024, completed=completed)
                time.sleep(30)
            execute('generate_' + mode, [code_dir / 'generate_condition.py', '--mode', mode])
            execute('evaluate_' + mode, [evaluator, '--references', references,
                    '--predictions', run / 'generation' / mode / 'predictions.jsonl',
                    '--output-directory', run / 'evaluation' / mode])
            completed.append(mode)
            if mode == 'sft_skill':
                execute('analyze_core_interaction', [code_dir / 'analyze_interactions.py', '--core-only'])
                for a, b in (('base', 'skill'), ('sft', 'sft_skill'), ('base', 'sft'), ('skill', 'sft_skill')):
                    execute('compare_' + a + '_to_' + b, [comparer, '--a', run / 'evaluation' / a,
                            '--b', run / 'evaluation' / b, '--bootstrap-replicates', '500',
                            '--output-directory', run / 'comparisons' / (a + '_to_' + b)])
        execute('analyze_full_interaction', [code_dir / 'analyze_interactions.py'])
        for a, b in (('base', 'prompt'), ('prompt', 'skill'), ('sft', 'sft_prompt'),
                     ('sft_prompt', 'sft_skill'), ('prompt', 'sft_prompt')):
            execute('compare_' + a + '_to_' + b, [comparer, '--a', run / 'evaluation' / a,
                    '--b', run / 'evaluation' / b, '--bootstrap-replicates', '500',
                    '--output-directory', run / 'comparisons' / (a + '_to_' + b)])
        status(state, status='complete', completed=completed,
               interaction=str((run / 'interaction_analysis/summary.json').relative_to(ROOT)))
    except BaseException as exc:
        status(state, status='failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
