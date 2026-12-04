#!/usr/bin/env python3
"""Replace two verified idle queue supervisors, without touching the active GPU job."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/03_scale_up"
E = ROOT / "outputs/experiments"
ISOLATED = HERE / "failure_isolation_v0_1"
SPECS = (
    {"name": "author_nlft", "control": E / "nlft_upstream_objective_qwen_v0_1/run_control_v0_1",
     "script": "run_nlft_upstream_after_ai_v0_1.py"},
    {"name": "strong_ai", "control": E / "strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1",
     "script": "run_strong_ai_after_nlft_v0_1.py"},
)


def cmd(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip()
    except (FileNotFoundError, ProcessLookupError):
        return ""


def atomic_state(path, value):
    temp = path.parent / f".queue_switch_{uuid.uuid4().hex}.tmp"
    try:
        with temp.open("x", encoding="utf8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    if ROOT != Path("/root/autodl-tmp/llm_function_atomization"):
        raise ValueError("Unexpected workspace")
    primary = json.loads((E / "scale_four_operations_v0_1/run_control_v0_2/state.json").read_text())
    if primary.get("status") != "running" or not cmd(primary.get("pid")):
        raise ValueError("The primary job is not active; refusing to change the queue")
    for spec in SPECS:
        path = spec["control"] / "state.json"
        state = json.loads(path.read_text(encoding="utf8"))
        expected_command = str(HERE / spec["script"])
        if (state.get("status") != "waiting" or state.get("stage") != "waiting_for_prior_gpu_jobs" or
                not cmd(state.get("pid")).endswith(expected_command)):
            raise ValueError(f"Supervisor no longer matches waiting process: {spec['name']}")
        new = ISOLATED / spec["script"]
        if not new.is_file():
            raise ValueError(f"Missing isolated supervisor: {new}")
        spec.update(old=state, old_command=expected_command, new_script=new, state_path=path)
    spawned = []
    swapped = []
    try:
        # These replacements block on the same locks held by the old waiting processes.
        for spec in SPECS:
            log = spec["control"] / f"run_isolated_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
            with log.open("x", encoding="utf8") as handle:
                child = subprocess.Popen([sys.executable, "-u", str(spec["new_script"])], cwd=ROOT,
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    env=os.environ.copy(), start_new_session=True, close_fds=True)
            spec.update(child=child, log=log)
            spawned.append(spec)
        time.sleep(1)
        for spec in SPECS:
            current = json.loads(spec["state_path"].read_text(encoding="utf8"))
            if (current != spec["old"] or spec["child"].poll() is not None or
                    not cmd(spec["child"].pid).endswith(str(spec["new_script"])) or
                    not cmd(current["pid"]).endswith(spec["old_command"])):
                raise RuntimeError(f"Queue changed while preparing: {spec['name']}")
        for spec in SPECS:
            archive = spec["control"] / f"replaced_waiting_state_{spec['old']['pid']}_{uuid.uuid4().hex[:8]}.json"
            with archive.open("x", encoding="utf8") as handle:
                json.dump({"previous_state": spec["old"], "replacement_pid": spec["child"].pid,
                    "replacement_script": str(spec["new_script"]),
                    "replacement_sha256": hashlib.sha256(spec["new_script"].read_bytes()).hexdigest()}, handle, indent=2)
                handle.write("\n")
            # Keep the downstream process checks pointed at a live, correctly named process.
            provisional = dict(spec["old"], pid=spec["child"].pid,
                               timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            atomic_state(spec["state_path"], provisional)
            swapped.append(spec)
        for spec in SPECS:
            old_pid = spec["old"]["pid"]
            if not cmd(old_pid).endswith(spec["old_command"]):
                raise RuntimeError(f"Old supervisor changed before termination: {spec['name']}")
            os.kill(old_pid, signal.SIGTERM)
        for spec in SPECS:
            for _ in range(100):
                latest = json.loads(spec["state_path"].read_text(encoding="utf8"))
                old_cmd = cmd(spec["old"]["pid"])
                if (not old_cmd and latest.get("pid") == spec["child"].pid and
                        latest.get("status") == "waiting" and
                        latest.get("stage") == "waiting_for_prior_gpu_jobs"):
                    break
                if spec["child"].poll() is not None:
                    raise RuntimeError(f"Replacement exited: {spec['name']}; see {spec['log']}")
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Replacement did not settle: {spec['name']}; see {spec['log']}")
            print("WAITING_SUPERVISOR_REPLACED", spec["name"], "old_pid", spec["old"]["pid"],
                  "new_pid", spec["child"].pid, "log", spec["log"], flush=True)
    except BaseException:
        # Before old processes are stopped, roll back provisional state and children.
        # Once an old process is gone, leave its replacement alive for inspection.
        for spec in reversed(swapped):
            if cmd(spec["old"]["pid"]).endswith(spec["old_command"]):
                atomic_state(spec["state_path"], spec["old"])
        for spec in spawned:
            if cmd(spec["old"]["pid"]).endswith(spec["old_command"]) and spec["child"].poll() is None:
                spec["child"].terminate()
        raise
    print("QUEUE_FAILURE_ISOLATION_READY", flush=True)


if __name__ == "__main__":
    main()
