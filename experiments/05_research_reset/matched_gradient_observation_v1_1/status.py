#!/usr/bin/env python3
"""Show the matched-gradient run state without reading any final-test answers."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_gradient_observation_v1_1'


def read(path):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else None


def main():
    preparation = read(BASE / 'data/manifest.json')
    launch = read(BASE / 'launch.json')
    progress = read(BASE / 'gradient_status.json')
    completed = read(BASE / 'gradients/manifest.json')
    analysis = read(BASE / 'analysis/summary.json')
    alive = False
    if launch:
        pid = int(launch['pid'])
        try:
            os.kill(pid, 0)
            command = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
            alive = b'matched_gradient_observation_v1_1/observe.py' in command
        except (ProcessLookupError, FileNotFoundError):
            pass
    if completed:
        state = 'complete'
    elif alive:
        state = 'running'
    elif launch:
        state = 'stopped_before_completion_check_log'
    else:
        state = 'not_launched'
    out = {'state': state,
           'prepared_groups': preparation['groups'] if preparation else None,
           'prepared_rows': preparation['rows'] if preparation else None,
           'progress': progress, 'gpu_sharing_authorized': launch.get('gpu_sharing_authorized') if launch else None,
           'analysis_complete': bool(analysis),
           'log': str((BASE / 'gradient.log').relative_to(ROOT)),
           'note': 'Progress reflects the last status write, not the exact current group. No causal or performance result is implied.'}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
