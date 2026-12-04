#!/usr/bin/env python3
"""Wait for the observation to finish and calibrate/analyze LoRA sketches."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'


def save(path, obj):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    status = out / 'lora_analysis_queue_status.json'
    while not (out / 'result.json').exists():
        if (out / 'failure.json').exists():
            save(status, {'status': 'observation_failed', 'updated_utc': datetime.now(timezone.utc).isoformat()})
            raise RuntimeError('observation failed')
        save(status, {'status': 'waiting_for_observation', 'updated_utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(30)
    completed = []
    for item in cfg['checkpoints']:
        name = item['name']
        save(status, {'status': 'analyzing', 'checkpoint': name, 'completed': completed,
                      'updated_utc': datetime.now(timezone.utc).isoformat()})
        path = out / 'analysis' / ('lora_' + name + '_final') / 'summary.json'
        if not path.exists():
            subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('analyze_lora.py')),
                            '--checkpoint', name], cwd=ROOT, check=True)
        if json.loads(path.read_text(encoding='utf8')).get('status') != 'complete_exploratory':
            raise ValueError('unexpected analysis result')
        completed.append(name)
    save(status, {'status': 'complete', 'completed': completed,
                  'updated_utc': datetime.now(timezone.utc).isoformat()})
    print('LORA_ANALYSIS_QUEUE_COMPLETE', completed, flush=True)


if __name__ == '__main__':
    main()
