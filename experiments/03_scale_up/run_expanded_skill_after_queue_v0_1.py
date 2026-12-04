#!/usr/bin/env python3
"""Queue the expanded fixed Skill composition after the current GPU work."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/expanded_skill_composition_v0_1"
CONTROL = OUTPUT / "run_control_v0_1"
PRIOR = ROOT / "outputs/experiments/continued_dpo_from_sft_v0_1/run_control_v0_1/state.json"
LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2/run_control_v0_2/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    temp = CONTROL / f"state.{os.getpid()}.tmp"
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(temp, CONTROL / "state.json")
    print("EXPANDED_SKILL_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def complete(path):
    if not path.exists():
        return False
    if json.loads(path.read_text(encoding="utf8")).get("status") != "complete":
        raise ValueError(f"Unexpected marker status: {path}")
    return True


def run(stage, script, marker, destination=None):
    if complete(marker):
        print("EXPANDED_SKILL_REUSE", stage, flush=True)
        return
    if destination is not None and destination.exists():
        if destination.is_symlink() or not destination.resolve().is_relative_to(OUTPUT.resolve()):
            raise ValueError("Refusing to move linked or external output")
        archive = OUTPUT / "interrupted"
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{stage}_{uuid.uuid4().hex[:8]}"
        os.rename(destination, target)
        print("EXPANDED_SKILL_PRESERVED_PARTIAL", destination, target, flush=True)
    state("running", stage)
    child = subprocess.run([sys.executable, "-u", str(HERE / script)], cwd=ROOT)
    if child.returncode or not complete(marker):
        raise RuntimeError(f"{stage} failed with exit {child.returncode} or no completed marker")


def previous_command(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8", "replace")
    except (FileNotFoundError, ProcessLookupError):
        return ""


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another expanded Skill supervisor holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        if not complete(OUTPUT / "data/manifest.json") or not complete(OUTPUT / "data/independent_audit_v0_1.json"):
            raise ValueError("Expanded Skill data or audit are incomplete")
        if not json.loads((OUTPUT / "data/independent_audit_v0_1.json").read_text(encoding="utf8")).get("passed"):
            raise ValueError("Expanded Skill data did not pass the audit")
        state("waiting", stage)
        while True:
            previous = json.loads(PRIOR.read_text(encoding="utf8")) if PRIOR.exists() else {}
            status = previous.get("status")
            pid = previous.get("pid")
            command = previous_command(pid) if isinstance(pid, int) else ""
            belongs = "run_continued_dpo_after_queue_v0_1.py" in command
            if status in ("complete", "failed") and not belongs:
                break
            if status in ("running", "waiting") and isinstance(pid, int) and not belongs:
                raise RuntimeError("Previous supervisor has a stale active state")
            time.sleep(30)
        if not complete(LARGER):
            raise ValueError("The larger v0.2 experiment is not complete")
        stage = "waiting_for_idle_gpu"
        state("waiting", stage, {"preceding_continued_dpo_status": status,
                                 "preceding_continued_dpo_detail": previous.get("detail")})
        while True:
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True)
            if not any(line.strip() for line in result.stdout.splitlines()):
                break
            time.sleep(30)
        stage = "evaluate"
        dest = OUTPUT / "skill_composition"
        run(stage, "eval_expanded_skill_composition_v0_1.py", dest / "run_provenance.json", dest)
        stage = "paired_summary"
        run(stage, "summarize_expanded_skill_composition_v0_1.py", OUTPUT / "paired_candidate_validation_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
