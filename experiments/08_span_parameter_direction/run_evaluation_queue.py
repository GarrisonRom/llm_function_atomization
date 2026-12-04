#!/usr/bin/env python3
"""Run all planned held-out development slices without overwriting results."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def status(path, payload):
    temp = path.with_name(path.name + '.partial')
    with temp.open('w', encoding='utf8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    plan = run / 'plan.json'
    if not plan.exists():
        raise FileNotFoundError(plan)
    if cfg['evaluation_pairs_per_family'] != 90:
        raise ValueError('queue slice plan assumes 90 evaluation pairs per family')
    jobs = []
    common = ('base', 'skill', 'full_sft', 'fewshot_sft', 'whole', 'primary', 'random',
              'forward_only', 'other_function', 'primary_skill')
    # Small early slice is followed automatically by the remaining 85 per family.
    for offset, count in ((0, 5), (5, 20), (25, 65)):
        for op in ('judge', 'produce', 'choose', 'change'):
            for condition in common + tuple(cfg['extra_roles'][op]):
                jobs.append({'operation': op, 'condition': condition, 'offset': offset, 'count': count})
    state_path = run / 'evaluation_queue_status.json'
    if state_path.exists():
        raise FileExistsError(state_path)
    state = {'status': 'running', 'total_jobs': len(jobs), 'completed_jobs': 0,
             'evaluator_sha256': sha(ROOT / 'experiments/08_span_parameter_direction/evaluate.py'),
             'plan_sha256': sha(plan), 'current': None, 'history': []}
    status(state_path, state)
    for number, job in enumerate(jobs, 1):
        op, condition, offset, count = job['operation'], job['condition'], job['offset'], job['count']
        folder = run / 'evaluation' / op / f'offset_{offset:03d}_count_{count:03d}' / condition
        summary = folder / 'summary.json'
        state['current'] = job | {'number': number}
        status(state_path, state)
        if summary.exists():
            saved = json.loads(summary.read_text(encoding='utf8'))
            if (saved.get('status') != 'complete_exploratory_slice' or saved.get('operation') != op
                    or saved.get('condition') != condition or saved.get('samples') != count * 5
                    or saved.get('plan_sha256') != state['plan_sha256']
                    or saved.get('predictions_sha256') != sha(folder / 'predictions.jsonl')
                    or saved.get('scores_sha256') != sha(folder / 'scores.jsonl')):
                raise ValueError('existing completed slice fails provenance checks: ' + str(folder))
            result, elapsed, action = 0, 0.0, 'verified_existing'
        else:
            if folder.exists():
                raise FileExistsError('unfinished slice needs inspection: ' + str(folder))
            cmd = ['/root/miniconda3/bin/python', '-u', 'experiments/08_span_parameter_direction/evaluate.py',
                   '--operation', op, '--condition', condition, '--offset-per-family', str(offset),
                   '--count-per-family', str(count)]
            print('EVALUATION_QUEUE_START', number, '/', len(jobs), job, flush=True)
            started = time.monotonic()
            result = subprocess.run(cmd, cwd=ROOT).returncode
            elapsed, action = round(time.monotonic()-started, 2), 'generated_or_reused'
        state['history'].append(job | {'returncode': result, 'elapsed_seconds': elapsed, 'action': action})
        state['completed_jobs'] = len(state['history'])
        if result:
            state['status'] = 'failed'
            status(state_path, state)
            raise SystemExit(result)
        status(state_path, state)
        print('EVALUATION_QUEUE_DONE', number, '/', len(jobs), job, elapsed, flush=True)
    state['status'], state['current'] = 'complete', None
    status(state_path, state)
    print('EVALUATION_QUEUE_COMPLETE', len(jobs), flush=True)


if __name__ == '__main__':
    main()
