#!/usr/bin/env python3
"""Launch the long experiment with a durable log and a detached session."""
import os
import pathlib
import subprocess
import sys
import time
import uuid

root = pathlib.Path.cwd().resolve()
control = root / "outputs/experiments/scale_four_operations_v0_1/run_control_v0_2"
control.mkdir(parents=True, exist_ok=True)
gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                     check=True, capture_output=True, text=True).stdout.strip()
if gpu:
    raise RuntimeError(f"GPU compute processes already present: {gpu}")
log_path = control / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with log_path.open("x", encoding="utf8") as log:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/run_complete_scale_v0_2.py")],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        env=os.environ.copy(), start_new_session=True, close_fds=True)
print("DETACHED_EXPERIMENT", child.pid, log_path, flush=True)
