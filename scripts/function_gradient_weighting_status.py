#!/usr/bin/env python3
"""Read the current single-seed functional-gradient weighting queue status."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
OUTPUT = BASE / 'function_gradient_weighting_v0_1'
LOG = BASE / 'function_gradient_weighting_v0_1.supervisor.log'
CONDITIONS = ('ordinary', 'alignment', 'shuffle')


def main():
    manifest_path = OUTPUT / 'data/manifest.json'
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding='utf8'))
        print('data:', data['train_count'], 'training rows;', data['reference_count'], 'reference rows')
    else:
        print('data: no local manifest; use this script on the training server for live status')
    if LOG.exists():
        lines = LOG.read_text(encoding='utf8', errors='replace').splitlines()
        events = [s for s in lines if any(t in s for t in (
            'FUNCTION_WEIGHT_STAGE_START', 'FUNCTION_WEIGHT_STAGE_EXIT', 'FUNCTION_WEIGHT_TRAIN_COMPLETE',
            'FUNCTION_WEIGHT_MATCHED_TRAINING', 'FUNCTION_WEIGHT_QUEUE_COMPLETE', 'Traceback',
            'OutOfMemoryError', 'ValueError', 'RuntimeError'))]
        print('latest queue events:')
        for event in events[-8:]:
            print(' ', event)
    else:
        print('supervisor log not available here; local output may be only a snapshot')
    for condition in CONDITIONS:
        folder = OUTPUT / 'adapters' / f'{condition}_seed20261117'
        result = folder / 'result.json'
        train_log = folder / 'train_log.jsonl'
        if result.exists():
            data = json.loads(result.read_text(encoding='utf8'))
            print(condition + ':', data['status'], 'steps', data['optimizer_steps'],
                  'training seconds', round(data['training_seconds_excluding_load_and_save'], 1))
        elif train_log.exists():
            lines = train_log.read_text(encoding='utf8').splitlines()
            if lines:
                rec = json.loads(lines[-1])
                print(condition + ':', 'latest recorded step', rec['step'],
                      'examples seen', rec['examples_seen'], 'epoch', rec['epoch'])
        else:
            print(condition + ':', 'no recorded training results in this location')
    print('queue complete:', (OUTPUT / 'queue_complete.json').exists())
    print('A recent log entry alone is not a process-liveness guarantee.')


if __name__ == '__main__':
    main()
