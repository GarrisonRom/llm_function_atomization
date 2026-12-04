#!/usr/bin/env python3
"""After the original queue, run four matched wording-robustness conditions."""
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
HERE = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
REWORDING = ROOT / 'configs/data/functional_skill_rewording_v0_1.json'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
COMPARER = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'
CORE = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'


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
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def free_mib():
    output = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, check=True, timeout=10).stdout.strip().splitlines()
    if len(output) != 1:
        raise ValueError('expected one GPU')
    return int(output[0])


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    queue = run / 'reworded_queue_v0_1'
    queue.mkdir(parents=True, exist_ok=False)
    state = queue / 'status.json'
    preflight_path = run / 'reworded_preflight_v0_1/summary.json'
    source = ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz'
    preflight = json.loads(preflight_path.read_text(encoding='utf8'))
    if (preflight.get('status') != 'passed' or preflight.get('references_sha256') != sha(source)
            or preflight.get('config_sha256') != sha(CONFIG) or preflight.get('rewording_sha256') != sha(REWORDING)
            or preflight.get('generator_sha256') != sha(HERE / 'generate_reworded_condition.py')
            or preflight.get('generator_core_sha256') != sha(CORE)):
        raise ValueError('reworded preflight missing, failed, or stale')
    scorers = {'produce_option_content': HERE / 'score_reworded_produce_choice.py',
               'table_claim_relaxed': HERE / 'score_reworded_table_claims.py',
               'code_extended_diagnostic': HERE / 'score_reworded_extended_code.py'}
    locked = [CONFIG, REWORDING, source, preflight_path, EVALUATOR, COMPARER, CORE,
              HERE / 'generate_reworded_condition.py', HERE / 'analyze_reworded_interactions.py',
              HERE / 'safe_code_verifier_v0_11.py', ROOT / 'scripts/safe_code_verifier_v0_10.py',
              Path(__file__), *scorers.values()]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in locked}
    (queue / 'locked_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    original_pid = int(json.loads((run / 'run_control/generation_queue_launch.json').read_text(encoding='utf8'))['pid'])
    completed = []
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'false'})

    def check_hashes():
        if any(sha(ROOT / rel) != value for rel, value in hashes.items()):
            raise ValueError('a locked reworded experiment input changed')

    def execute(name, *args):
        check_hashes()
        with (queue / (name + '.log')).open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', *map(str, args)], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            status(state, status=name, child_pid=child.pid, completed=completed)
            code = child.wait()
        if code:
            raise RuntimeError(name + ' failed; inspect its log')

    def compare(name, a, b, dest):
        execute(name, COMPARER, '--a', a, '--b', b, '--bootstrap-replicates', '500',
                '--output-directory', dest)

    def score(view, subset, scorer, mode):
        folder = run / 'supplemental_reworded_v0_1' / view / subset / mode
        if folder.exists():
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
            generation = run / ('generation' if view == 'original' else 'generation_reworded_v0_1') / mode
            result = json.loads((generation / 'result.json').read_text(encoding='utf8'))
            if (summary.get('status') != 'candidate_contract_evaluation_not_human_reviewed'
                    or summary.get('references_sha256') != sha(source)
                    or summary.get('predictions_sha256') != sha(generation / 'predictions.jsonl')
                    or result.get('prediction_sha256') != summary.get('predictions_sha256')
                    or summary.get('evaluator_sha256') != sha(scorer)
                    or summary.get('per_sample_sha256') != sha(folder / 'per_sample.jsonl')):
                raise ValueError('existing reworded diagnostic has mismatched provenance: ' + str(folder))
        else:
            execute('score_' + subset + '_' + view + '_' + mode, scorer, '--view', view, '--mode', mode)

    try:
        while True:
            check_hashes()
            original = json.loads((run / 'generation_queue/status.json').read_text(encoding='utf8'))
            if original.get('status') == 'complete':
                break
            if original.get('status') == 'failed' or not alive(original_pid):
                raise RuntimeError('original six-condition queue stopped before completion')
            status(state, status='waiting_for_original_queue', original_status=original.get('status'), completed=completed)
            time.sleep(30)
        order = ('base', 'sft', 'skill', 'sft_skill')
        for mode in order:
            while True:
                check_hashes()
                free = free_mib()
                if free >= cfg['gpu_min_free_gib'] * 1024:
                    break
                status(state, status='waiting_for_gpu_memory', next_condition=mode, free_mib=free, completed=completed)
                time.sleep(30)
            execute('generate_' + mode, HERE / 'generate_reworded_condition.py', '--mode', mode)
            execute('evaluate_' + mode, EVALUATOR, '--references', source,
                    '--predictions', run / 'generation_reworded_v0_1' / mode / 'predictions.jsonl',
                    '--output-directory', run / 'evaluation_reworded_v0_1' / mode)
            compare('compare_wording_' + mode, run / 'evaluation' / mode,
                    run / 'evaluation_reworded_v0_1' / mode, run / 'reworded_comparisons_v0_1/strict' / mode)
            for subset, scorer in scorers.items():
                for view in ('original', 'reworded'):
                    score(view, subset, scorer, mode)
                folder = run / 'supplemental_reworded_v0_1'
                compare('compare_' + subset + '_wording_' + mode,
                        folder / 'original' / subset / mode, folder / 'reworded' / subset / mode,
                        run / 'reworded_comparisons_v0_1' / subset / mode)
            completed.append(mode)
        execute('analyze_reworded_interactions', HERE / 'analyze_reworded_interactions.py', '--core-only')
        pairs = (('base', 'sft'), ('base', 'skill'), ('sft', 'sft_skill'), ('skill', 'sft_skill'))
        for a, b in pairs:
            compare('compare_reworded_' + a + '_to_' + b, run / 'evaluation_reworded_v0_1' / a,
                    run / 'evaluation_reworded_v0_1' / b,
                    run / 'reworded_condition_comparisons_v0_1/strict' / (a + '_to_' + b))
            for subset in scorers:
                folder = run / 'supplemental_reworded_v0_1/reworded' / subset
                compare('compare_reworded_' + subset + '_' + a + '_to_' + b, folder / a, folder / b,
                        run / 'reworded_condition_comparisons_v0_1' / subset / (a + '_to_' + b))
        status(state, status='complete', completed=completed)
    except BaseException as exc:
        status(state, status='failed', completed=completed, error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
