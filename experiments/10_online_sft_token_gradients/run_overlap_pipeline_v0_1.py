#!/usr/bin/env python3
"""Index and analyze overlapping windows in order, stopping on any failure."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
scripts = root / 'experiments/10_online_sft_token_gradients'
control = root / 'outputs/experiments/research_reset_v0_1/overlapping_span_analysis_v0_1_control'
control.mkdir(parents=True, exist_ok=True)
status = control / 'pipeline_status.json'
if status.exists():
    raise FileExistsError('refusing to overwrite pipeline status')


def report(value):
    value['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = status.with_name(status.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, status)


for step, name in [('indexing', 'extract_overlapping_spans_v0_1.py'), ('analyzing', 'analyze_overlapping_spans_v0_1.py')]:
    report({'status': 'running', 'phase': step})
    result = subprocess.run([sys.executable, '-u', str(scripts / name)], cwd=root)
    if result.returncode:
        report({'status': 'failed', 'phase': step, 'exit_code': result.returncode})
        raise SystemExit(result.returncode)
report({'status': 'complete', 'phase': 'complete'})
print('OVERLAP_PIPELINE_COMPLETE', flush=True)
