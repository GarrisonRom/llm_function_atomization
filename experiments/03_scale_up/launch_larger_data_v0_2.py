#!/usr/bin/env python3
"""Launch CPU-only construction of the separate larger train/dev view."""
import os
import pathlib
import subprocess
import sys
import time
import uuid

root = pathlib.Path.cwd().resolve()
experiment = root / "outputs/experiments/scale_four_operations_v0_2"
control = experiment / "data_build_control"
control.mkdir(parents=True, exist_ok=True)
if (experiment / "data").exists():
    raise FileExistsError("Larger data view already exists; refusing to overwrite")
log_path = control / f"build_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with log_path.open("x", encoding="utf8") as log:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/build_larger_data_v0_2.py")],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        env=os.environ.copy(), start_new_session=True, close_fds=True)
print("DETACHED_LARGER_DATA", child.pid, log_path, flush=True)
