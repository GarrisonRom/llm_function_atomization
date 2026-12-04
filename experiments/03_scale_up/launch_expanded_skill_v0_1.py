#!/usr/bin/env python3
"""Launch the queued Skill composition analysis with a retained log."""
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

root = Path.cwd().resolve()
control = root / "outputs/experiments/expanded_skill_composition_v0_1/run_control_v0_1"
control.mkdir(parents=True, exist_ok=True)
log = control / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with log.open("x", encoding="utf8") as handle:
    child = subprocess.Popen([sys.executable, "-u", str(root / "experiments/03_scale_up/run_expanded_skill_after_queue_v0_1.py")],
                             cwd=root, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                             env=os.environ.copy(), start_new_session=True, close_fds=True)
print("DETACHED_EXPANDED_SKILL", child.pid, str(log), flush=True)
