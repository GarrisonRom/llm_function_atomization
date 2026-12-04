#!/usr/bin/env python3
"""Start channel ablations after observation, analysis, and GPU checks."""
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
    status = out / 'channel_intervention_queue_status.json'
    while True:
        if (out / 'failure.json').exists():
            save(status, {'status': 'observation_failed', 'updated_utc': datetime.now(timezone.utc).isoformat()})
            raise RuntimeError('observation failed')
        analysis = out / 'analysis_queue_status.json'
        done = analysis.exists() and json.loads(analysis.read_text(encoding='utf8')).get('status') == 'complete'
        if done:
            query = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
            if len(query) == 1 and int(query[0]) >= cfg['gpu_min_free_gib'] * 1024:
                break
            reason = 'waiting_for_free_gpu_memory'
        else:
            reason = 'waiting_for_observation_and_channel_analysis'
        save(status, {'status': reason, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(30)
    save(status, {'status': 'running', 'updated_utc': datetime.now(timezone.utc).isoformat()})
    try:
        subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('intervene_channels.py'))], cwd=ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        save(status, {'status': 'failed', 'returncode': exc.returncode,
                      'updated_utc': datetime.now(timezone.utc).isoformat()})
        raise
    result = out / 'channel_interventions_v0_1/result.json'
    if not result.exists() or json.loads(result.read_text(encoding='utf8')).get('status') != 'complete_exploratory':
        raise ValueError('intervention result incomplete')
    save(status, {'status': 'complete', 'updated_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    main()
