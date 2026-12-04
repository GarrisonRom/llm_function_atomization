#!/usr/bin/env python3
"""Wait for completed observation, then analyze each checkpoint on CPU."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'


def save(path, value):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    state = out / 'analysis_queue_status.json'
    while True:
        failure = out / 'failure.json'
        result = out / 'result.json'
        if failure.exists():
            save(state, {'status': 'observation_failed', 'failure': str(failure.relative_to(ROOT)),
                         'updated_utc': datetime.now(timezone.utc).isoformat()})
            raise RuntimeError('observation failed; analysis is not started')
        if result.exists():
            if json.loads(result.read_text(encoding='utf8')).get('status') != 'complete_unreviewed_neuron_channel_observation':
                raise ValueError('unexpected observation result status')
            break
        save(state, {'status': 'waiting_for_observation', 'updated_utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(30)
    done = []
    for item in cfg['checkpoints']:
        name = item['name']
        save(state, {'status': 'analyzing', 'checkpoint': name, 'completed': done,
                     'updated_utc': datetime.now(timezone.utc).isoformat()})
        result_path = out / 'analysis' / (name + '_final') / 'summary.json'
        if not result_path.exists():
            subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('analyze.py')),
                            '--checkpoint', name], cwd=ROOT, check=True)
        if json.loads(result_path.read_text(encoding='utf8')).get('status') != 'complete_exploratory':
            raise ValueError('analysis result not complete: ' + name)
        done.append(name)
    save(state, {'status': 'complete', 'completed': done, 'updated_utc': datetime.now(timezone.utc).isoformat()})
    print('NEURON_ANALYSIS_QUEUE_COMPLETE', done, flush=True)


if __name__ == '__main__':
    main()
