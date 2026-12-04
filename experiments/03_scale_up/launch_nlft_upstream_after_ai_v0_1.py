#!/usr/bin/env python3
"""Launch the author-style objective supervisor with a unique log."""
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

root = Path.cwd().resolve()
control = root / "outputs/experiments/nlft_upstream_objective_qwen_v0_1/run_control_v0_1"
control.mkdir(parents=True, exist_ok=True)
log = control / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with log.open("x", encoding="utf8") as handle:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/run_nlft_upstream_after_ai_v0_1.py")],
                             cwd=root, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                             env=os.environ.copy(), start_new_session=True, close_fds=True)
print("DETACHED_NLFT_UPSTREAM_OBJECTIVE", child.pid, str(log), flush=True)
