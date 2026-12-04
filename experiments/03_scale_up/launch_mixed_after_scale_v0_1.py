#!/usr/bin/env python3
"""Launch a waiting, detached mixed-adapter comparison."""
import os
import pathlib
import subprocess
import sys
import time
import uuid

root = pathlib.Path.cwd().resolve()
control = root / "outputs/experiments/scale_four_operations_v0_1/mixed_run_control_v0_1"
control.mkdir(parents=True, exist_ok=True)
log_path = control / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with log_path.open("x", encoding="utf8") as log:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/run_mixed_after_scale_v0_1.py")],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        env=os.environ.copy(), start_new_session=True, close_fds=True)
print("DETACHED_MIXED_EXPERIMENT", child.pid, log_path, flush=True)
