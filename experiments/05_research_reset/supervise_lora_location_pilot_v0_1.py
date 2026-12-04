#!/usr/bin/env python3
"""Run placement conditions sequentially; stop on the first failed stage."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/lora_location_pilot/run_control'
SCRIPT = ROOT / 'experiments/05_research_reset/run_lora_location_pilot_v0_1.py'
CONDITIONS = ('qv_r8', 'qkvo_r4', 'qkvo_r8', 'attention_mlp_r8')


def update(payload):
    payload['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = RUN / 'state.json.tmp'
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, RUN / 'state.json')


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'supervisor_pid': os.getpid(), 'current': None, 'completed': [], 'failed': None}
    update(state)
    for name in CONDITIONS:
        for action in ('train', 'evaluate'):
            log_path = RUN / f'{name}_{action}.log'
            command = [sys.executable, str(SCRIPT), '--action', action, '--condition', name]
            started = time.time()
            with log_path.open('x', encoding='utf8') as log:
                proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state['current'] = {'condition': name, 'action': action, 'pid': proc.pid,
                                    'started_utc': datetime.now(timezone.utc).isoformat(), 'log': str(log_path)}
                update(state)
                code = proc.wait()
            record = {'condition': name, 'action': action, 'returncode': code, 'elapsed_seconds': time.time() - started}
            if code:
                state.update({'status': 'failed', 'failed': record, 'current': None})
                update(state)
                print('LOCATION_STAGE_FAILED', json.dumps(record), flush=True)
                return code
            state['completed'].append(record)
            state['current'] = None
            update(state)
            print('LOCATION_STAGE_COMPLETE', json.dumps(record), flush=True)
    state['status'] = 'complete'
    update(state)
    return 0


if __name__ == '__main__':
    sys.exit(main())
