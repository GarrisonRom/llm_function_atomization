#!/usr/bin/env python3
"""Run the classifier-selected span-direction SFT comparison sequentially."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/supervised_guided_sft_v0_1.json'
SCRIPT = ROOT / 'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py'


def atomic(path, value):
    tmp = path.with_name(path.name + '.partial.' + str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rank(*args):
    return hashlib.sha256('|'.join(map(str, args)).encode('utf8')).hexdigest()


def summarize(cfg, output):
    results = {(op, arm): read(output/'arms'/op/arm/'result.json')
               for op in cfg['operations'] for arm in cfg['arms']}
    if any(item['status'] != 'complete' for item in results.values()):
        raise ValueError('cannot summarize incomplete arm')
    pairs = {}
    review = []
    review_key = []
    for op in cfg['operations']:
        pairs[op] = {}
        base = results[(op, 'ordinary_sft')]['evaluation']
        for arm in cfg['arms']:
            current = results[(op, arm)]['evaluation']
            comparisons = {}
            for eval_op in cfg['operations']:
                b = {r['sample_id']: r['nll'] for r in base[eval_op]['per_answer']}
                c = {r['sample_id']: r['nll'] for r in current[eval_op]['per_answer']}
                if set(b) != set(c):
                    raise ValueError('unpaired evaluation samples')
                differences = [c[sid] - b[sid] for sid in sorted(b)]
                comparisons[eval_op] = {'n': len(differences),
                    'mean_nll': current[eval_op]['mean_reference_token_nll_per_answer'],
                    'mean_nll_difference_from_ordinary': sum(differences)/len(differences),
                    'answers_with_lower_nll': sum(x < -1e-8 for x in differences),
                    'answers_with_higher_nll': sum(x > 1e-8 for x in differences)}
            pairs[op][arm] = comparisons
        by_arm = {}
        for arm in cfg['arms']:
            path = output/'arms'/op/arm/'generations.jsonl'
            by_arm[arm] = {r['sample_id']: r for r in (json.loads(line) for line in path.read_text(encoding='utf8').splitlines())}
        ids = set(by_arm[cfg['arms'][0]])
        if any(set(by_arm[arm]) != ids for arm in cfg['arms']):
            raise ValueError('generation examples differ between arms')
        for sid in sorted(ids):
            source = by_arm['ordinary_sft'][sid]
            ordered = sorted(cfg['arms'], key=lambda arm: rank(cfg['seed'], sid, arm))
            labels = ['A', 'B', 'C', 'D']
            review.append({'sample_id': sid, 'operation': op, 'prompt': source['prompt'],
                           'reference_unverified': source['reference'],
                           'outputs': {label: by_arm[arm][sid]['generated'] for label, arm in zip(labels, ordered, strict=True)},
                           'review_status': 'not_reviewed'})
            review_key.append({'sample_id': sid, 'mapping': dict(zip(labels, ordered, strict=True))})
    atomic(output/'comparison_summary.json', {
        'status': 'complete_exploratory', 'arms': cfg['arms'], 'operations': cfg['operations'],
        'comparison': pairs, 'human_review_questions': len(review),
        'meaning': 'negative per-answer reference NLL difference is lower loss, not verified task correctness',
        'limitations': cfg['limitations'], 'completed_utc': datetime.now(timezone.utc).isoformat()})
    with (output/'blind_review.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for item in review:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    atomic(output/'blind_review_key.json', {'items': review_key})


def main():
    cfg = read(CONFIG)
    output = ROOT / cfg['output_directory']
    control = output.with_name(output.name + '_control')
    if output.exists() or control.exists():
        raise FileExistsError('refusing to overwrite experiment or control directory')
    control.mkdir(parents=True)
    start = time.monotonic()
    completed = []
    status = control/'queue_status.json'
    environment = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OPENBLAS_NUM_THREADS': '2',
                   'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'}
    try:
        jobs = [('prepare', [sys.executable, '-u', str(SCRIPT), 'prepare'])]
        for op in cfg['operations']:
            for arm in cfg['arms']:
                jobs.append((op + '__' + arm, [sys.executable, '-u', str(SCRIPT), 'arm', '--operation', op, '--arm', arm]))
        for name, cmd in jobs:
            log = control/(name + '.log')
            with log.open('xb', buffering=0) as stream:
                process = subprocess.Popen(cmd, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT)
                atomic(status, {'status': 'running', 'current': name, 'child_pid': process.pid,
                                'completed': completed, 'total_jobs': len(jobs),
                                'elapsed_seconds': round(time.monotonic()-start, 1),
                                'updated_utc': datetime.now(timezone.utc).isoformat()})
                print('GUIDED_QUEUE_START', name, process.pid, flush=True)
                code = process.wait()
            if code:
                raise RuntimeError('job failed: ' + name + '; exit=' + str(code) + '; log=' + str(log))
            completed.append(name)
            print('GUIDED_QUEUE_DONE', name, flush=True)
        summarize(cfg, output)
        atomic(status, {'status': 'complete', 'completed': completed, 'total_jobs': len(jobs),
                        'elapsed_seconds': round(time.monotonic()-start, 1),
                        'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('GUIDED_QUEUE_COMPLETE', flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed_or_interrupted', 'completed': completed, 'error': str(exc),
                        'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-start, 1)})
        raise


if __name__ == '__main__':
    main()
