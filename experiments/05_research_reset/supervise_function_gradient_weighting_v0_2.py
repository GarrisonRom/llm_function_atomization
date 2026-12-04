#!/usr/bin/env python3
"""Run and stop-on-error a single-seed weighting study; preserve all logs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
TRAIN = ROOT / 'experiments/05_research_reset/train_function_gradient_weighting_v0_2.py'
EVAL = ROOT / 'experiments/05_research_reset/evaluate_function_gradient_weighting_v0_2.py'
CONDITIONS = ('ordinary', 'alignment', 'shuffle')
SEED = 20261117


def stage(label, args):
    print('FUNCTION_WEIGHT_STAGE_START', label, time.strftime('%Y-%m-%dT%H:%M:%S%z'), flush=True)
    completed = subprocess.run([sys.executable, '-u', *map(str, args)], cwd=ROOT, check=False)
    print('FUNCTION_WEIGHT_STAGE_EXIT', label, completed.returncode, flush=True)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    stage('prepare', [TRAIN, '--action', 'prepare'])
    for condition in CONDITIONS:
        stage('train:' + condition, [TRAIN, '--action', 'train', '--condition', condition, '--seed', SEED])
    results = [json.loads((DEST / 'adapters' / f'{condition}_seed{SEED}' / 'result.json').read_text(encoding='utf8'))
               for condition in CONDITIONS]
    fields = ('initial_trainable_parameters_sha256', 'training_order_sha256', 'data_sha256',
              'data_manifest_sha256', 'source_data_sha256', 'annotation_sha256', 'reference_sha256',
              'optimizer_steps', 'examples_seen')
    for field in fields:
        if len({r[field] for r in results}) != 1:
            raise ValueError('training conditions differ on ' + field)
    print('FUNCTION_WEIGHT_MATCHED_TRAINING', json.dumps({field: results[0][field] for field in fields}), flush=True)
    for condition in CONDITIONS:
        for mode in ('answers', 'ppl'):
            stage(f'{mode}:{condition}', [EVAL, '--condition', condition, '--seed', SEED, '--mode', mode])
    (DEST / 'queue_complete.json').write_text(json.dumps({'status': 'complete', 'seed': SEED,
        'conditions': CONDITIONS, 'matched_fields': {field: results[0][field] for field in fields},
        'note': 'One seed; candidate development only; see condition artifacts and limitations.'}, indent=2) + '\n', encoding='utf8')
    print('FUNCTION_WEIGHT_QUEUE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
