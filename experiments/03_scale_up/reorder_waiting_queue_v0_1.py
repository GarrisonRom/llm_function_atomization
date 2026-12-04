#!/usr/bin/env python3
"""Prioritize larger training by replacing only verified waiting supervisors.

The active main run is never touched. Existing logs are retained, and each
replacement has the same output-control directory and locking discipline.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

root = Path.cwd().resolve()
assert root == Path("/root/autodl-tmp/llm_function_atomization")
base = root / "outputs/experiments"
here = root / "experiments/03_scale_up"
primary_state = base / "scale_four_operations_v0_1/run_control_v0_2/state.json"
primary = json.loads(primary_state.read_text(encoding="utf8"))
if primary.get("status") != "running":
    raise ValueError("Primary is not running; do not alter the queue")

specs = [
    {"label": "larger", "control": base / "scale_four_operations_v0_2/run_control_v0_2",
     "old_script": "run_larger_scale_v0_2.py", "new_script": "run_larger_scale_v0_3.py",
     "old_stage": "waiting_for_prior_gpu_jobs", "new_stage": "waiting_for_primary_experiment",
     "sha256": "9e4de03ae37f60e9df122be94caba407c94e8d2a3d68b13ed81ffa825d2e5596"},
    {"label": "mixed", "control": base / "scale_four_operations_v0_1/mixed_run_control_v0_1",
     "old_script": "run_mixed_after_scale_v0_1.py", "new_script": "run_mixed_after_larger_v0_2.py",
     "old_stage": "waiting_for_primary", "new_stage": "waiting_for_primary",
     "sha256": "754b1a8f8494c1ac25d2ea73e6e637cc13ca6aa38153078d2eb137b5978df8d6"},
]
for spec in specs:
    state = json.loads((spec["control"] / "state.json").read_text(encoding="utf8"))
    pid = state["pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8").strip()
    if state["status"] != "waiting" or state["stage"] != spec["old_stage"]:
        raise ValueError(f"Unexpected state for {spec['label']}: {state}")
    if not command.endswith(str(here / spec["old_script"])):
        raise ValueError(f"Unexpected process for {spec['label']}: {command}")
    script = here / spec["new_script"]
    if hashlib.sha256(script.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected replacement script hash: {script}")
    spec["pid"] = pid

# Mixed first prevents it from starting alongside the larger run if the
# primary happens to finish during queue replacement.
for spec in reversed(specs):
    pid = spec["pid"]
    current = json.loads((spec["control"] / "state.json").read_text(encoding="utf8"))
    if current.get("pid") != pid or current.get("status") != "waiting" or current.get("stage") != spec["old_stage"]:
        raise ValueError(f"Queue changed during replacement: {spec['label']}")
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        proc = Path(f"/proc/{pid}/stat")
        if not proc.exists() or proc.read_text().split()[2] == "Z":
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f"Waiting process did not terminate: {pid}")
    old_path = spec["control"] / f"reordered_prior_state_{pid}.json"
    with old_path.open("x", encoding="utf8") as handle:
        json.dump(current, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    log = spec["control"] / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
    with log.open("x", encoding="utf8") as output:
        process = subprocess.Popen([sys.executable, "-u", str(here / spec["new_script"])],
                                   cwd=root, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, env=os.environ.copy(),
                                   start_new_session=True, close_fds=True)
    for _ in range(100):
        latest = json.loads((spec["control"] / "state.json").read_text(encoding="utf8"))
        if latest.get("pid") == process.pid:
            if latest.get("status") not in ("waiting", "running"):
                raise RuntimeError(f"Replacement failed: {latest}")
            break
        if process.poll() is not None:
            raise RuntimeError(f"Replacement exited early; see {log}")
        time.sleep(0.1)
    else:
        raise RuntimeError(f"Replacement did not write state; see {log}")
    print("QUEUE_REPLACED", spec["label"], "old_pid", pid, "new_pid", process.pid,
          "new_state", json.dumps(latest), "log", log, flush=True)

print("QUEUE_ORDER", "primary -> larger -> mixed -> cross -> prompt", flush=True)
