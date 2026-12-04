#!/usr/bin/env python3
"""Wait for the matched training queue, then evaluate its completed adapters."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
EXPERIMENTS = ROOT / 'experiments/07_neuron_channel_gradient'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'


def atomic(path, obj):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def process_alive(pid):
    path = Path('/proc') / str(pid) / 'stat'
    if not path.exists():
        return False
    try:
        return path.read_text(encoding='utf8').split(') ', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, IndexError):
        return False


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    control = run / 'evaluation_queue'
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'status': 'waiting_for_training', 'completed': [], 'started_utc': datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()

    def record(**fields):
        status.update(fields)
        status['elapsed_seconds'] = round(time.monotonic() - started, 2)
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic(control / 'status.json', status)

    def run_command(label, command, expected):
        if expected.exists():
            raise FileExistsError('refusing to replace previous output: ' + str(expected))
        log = control / (label + '.log')
        if log.exists():
            raise FileExistsError(log)
        record(status='running', current=label)
        env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
        with log.open('x', encoding='utf8') as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode != 0 or not expected.exists():
            raise RuntimeError(f'{label} failed or output missing (exit {result.returncode}); see {log}')
        status['completed'].append(label)
        record(status='running', current=label)

    def wait_memory():
        while True:
            process = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, check=True)
            free = [int(s.strip()) / 1024 for s in process.stdout.splitlines() if s.strip()]
            if len(free) != 1:
                raise RuntimeError('expected one GPU')
            if free[0] >= cfg['gpu_min_free_gib']:
                return
            record(status='waiting_for_gpu_memory', gpu_free_gib=round(free[0], 3))
            time.sleep(30)

    try:
        record()
        while True:
            path = run / 'queue/status.json'
            if path.exists():
                training = json.loads(path.read_text(encoding='utf8'))
                if training['status'] == 'training_complete':
                    break
                if training['status'] == 'failed_or_interrupted':
                    raise RuntimeError('training queue failed: ' + training.get('message', 'unknown'))
            launch = json.loads((run / 'run_control/training_launch.json').read_text(encoding='utf8'))
            if not process_alive(launch['pid']):
                raise RuntimeError('training queue process ended before completed status')
            time.sleep(30)
        run_command('training_signal_analysis', [sys.executable, '-u', str(EXPERIMENTS / 'analyze_cluster_training.py')],
                    run / 'training_analysis/summary.json')
        reference = ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz'
        for condition in cfg['conditions']:
            wait_memory()
            run_command('generate_' + condition,
                        [sys.executable, '-u', str(EXPERIMENTS / 'generate_cluster_guided_sft.py'), '--condition', condition],
                        run / 'generation' / condition / 'result.json')
            run_command('evaluate_' + condition,
                        [sys.executable, '-u', str(EVALUATOR), '--references', str(reference), '--predictions',
                         str(run / 'generation' / condition / 'predictions.jsonl'), '--output-directory',
                         str(run / 'evaluation' / condition)],
                        run / 'evaluation' / condition / 'summary.json')
            wait_memory()
            run_command('reference_ppl_' + condition,
                        [sys.executable, '-u', str(EXPERIMENTS / 'evaluate_cluster_reference_ppl.py'), '--condition', condition],
                        run / 'reference_ppl' / condition / 'summary.json')
        run_command('paired_evaluation_analysis',
                    [sys.executable, '-u', str(EXPERIMENTS / 'analyze_cluster_evaluation.py')],
                    run / 'evaluation_comparison/summary.json')
        record(status='complete', current=None)
        print('CLUSTER_EVALUATION_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        record(status='failed_or_interrupted', type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
