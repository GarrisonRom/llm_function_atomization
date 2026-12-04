#!/usr/bin/env python3
"""Launch the pinned stronger-judge checkpoint download without using the GPU."""
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

root = Path.cwd().resolve()
control = root / "models/base/qwen3_8b_download_control_v0_1"
control.mkdir(parents=True, exist_ok=True)
log = control / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
environment = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1")
with log.open("x", encoding="utf8") as handle:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/download_qwen3_8b_judge_v0_1.py")],
                             cwd=root, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                             env=environment, start_new_session=True, close_fds=True)
print("DETACHED_QWEN8B_DOWNLOAD", child.pid, str(log), flush=True)
