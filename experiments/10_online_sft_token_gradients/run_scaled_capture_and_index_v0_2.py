#!/usr/bin/env python3
"""Run scaled SFT capture and exhaustive window indexing sequentially."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

root = Path(__file__).resolve().parents[2]
scripts = root / 'experiments/10_online_sft_token_gradients'
control = root / 'outputs/experiments/research_reset_v0_1/overlapping_span_scaled_v0_2_control'
control.mkdir(parents=True, exist_ok=True)
status = control / 'pipeline_status.json'
if status.exists():
    raise FileExistsError('refusing to overwrite pipeline status')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(payload):
    payload['updated_utc'] = datetime.now(timezone.utc).isoformat()
    tmp = status.with_name(status.name + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, status)


phases = [('capture', 'train_overlap_scaled_v0_2.py'),
          ('index', 'extract_overlapping_spans_scaled_v0_2.py')]
try:
    for phase, name in phases:
        script = scripts / name
        report({'status': 'running', 'phase': phase, 'pipeline_pid': os.getpid(),
                'phase_script': name, 'phase_script_sha256': sha(script)})
        print('SCALED_PIPELINE_PHASE', phase, flush=True)
        result = subprocess.run([sys.executable, '-u', str(script)], cwd=root)
        if result.returncode:
            report({'status': 'failed', 'phase': phase, 'exit_code': result.returncode})
            raise SystemExit(result.returncode)
    report({'status': 'complete', 'phase': 'index_complete'})
    print('SCALED_CAPTURE_AND_INDEX_COMPLETE', flush=True)
except Exception as exc:
    report({'status': 'failed', 'phase': phase, 'type': type(exc).__name__,
            'message': str(exc), 'traceback': traceback.format_exc()})
    raise
