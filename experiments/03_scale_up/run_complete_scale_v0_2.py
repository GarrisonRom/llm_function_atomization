#!/usr/bin/env python3
"""Run validation, gated AI feedback, frozen testing and summaries in sequence."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import resume_scale_validation_v0_2 as resume

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
CONTROL = OUTPUT / "run_control_v0_2"


def state(status, stage, detail=None):
    data = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("SUPERVISOR_STATE", json.dumps(data), flush=True)


def run(stage, script, *args):
    state("running", stage)
    result = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if result.returncode:
        raise RuntimeError(f"{stage} exited with {result.returncode}")


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A scale supervisor already holds the lock")
    stage = "validation"
    try:
        run(stage, "resume_scale_validation_v0_2.py")
        stage = "ai_feedback"
        run(stage, "run_ai_feedback_v0_2.py")
        stage = "validation_summary"
        validation_summary = OUTPUT / "summary_candidate_validation_v0_2.json"
        if not resume.verify(validation_summary):
            run(stage, "summarize_scale_v0_2.py", "--split", "candidate_validation")
        stage = "freeze_final_data"
        final_data = OUTPUT / "final_data"
        if not resume.verify(final_data / "manifest.json"):
            resume.preserve_partial(final_data, "final_data")
            run(stage, "freeze_test_data_v0_2.py")
        manifest = json.loads((final_data / "manifest.json").read_text(encoding="utf8"))
        for op in resume.OPS:
            stage = f"final_test_{op}"
            todo = []
            for condition in manifest["conditions_by_operation"][op]:
                directory = OUTPUT / "final_results/evaluation" / op / condition
                if not resume.verify(directory / "metrics.json"):
                    resume.preserve_partial(directory, f"final_{op}_{condition}")
                    todo.append(condition)
            if todo:
                run(stage, "eval_frozen_test_v0_3.py", "--operation", op, "--conditions", *todo)
        stage = "final_summary"
        summary = OUTPUT / "summary_final_test_v0_2.json"
        if not resume.verify(summary):
            run(stage, "summarize_scale_v0_2.py", "--split", "final_test")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
