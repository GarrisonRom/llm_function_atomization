#!/usr/bin/env python3
"""Wait for the main experiment, then run the predefined shared-adapter contrast."""
from __future__ import annotations

import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import resume_scale_validation_v0_2 as resume

OUTPUT = resume.OUTPUT
CONTROL = OUTPUT / "mixed_run_control_v0_1"
PRIMARY = OUTPUT / "run_control_v0_2/state.json"
LARGER = OUTPUT.parent / "scale_four_operations_v0_2/run_control_v0_2/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("MIXED_CONTROL", json.dumps(value), flush=True)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A mixed experiment supervisor already holds the lock")
    stage = "waiting_for_primary"
    try:
        state("waiting", stage)
        while True:
            primary = json.loads(PRIMARY.read_text(encoding="utf8")) if PRIMARY.exists() else {}
            if primary.get("status") == "complete":
                break
            if primary.get("status") == "failed":
                raise RuntimeError("The primary experiment failed and must be resumed first")
            time.sleep(30)
        stage = "waiting_for_larger_run"
        state("waiting", stage)
        while True:
            larger = json.loads(LARGER.read_text(encoding="utf8")) if LARGER.exists() else {}
            if larger.get("status") == "complete":
                break
            if larger.get("status") == "failed":
                raise RuntimeError(f"The larger experiment failed: {larger.get('detail')}")
            time.sleep(30)
        stage = "training"
        state("running", stage)
        destination = OUTPUT / "adapters/mixed/sft"
        resume.run("mixed", "sft", "train_mixed_sft_v0_1.py", [], destination / "result.json", destination)
        for split in ("candidate_validation", "final_test"):
            result_root = OUTPUT if split == "candidate_validation" else OUTPUT / "final_results"
            for op in resume.OPS:
                for condition in ("mixed_sft", "mixed_sft_skill"):
                    stage = f"{split}_{op}_{condition}"
                    state("running", stage)
                    dest = result_root / "evaluation" / op / condition
                    resume.run(op, stage, "eval_mixed_sft_v0_1.py",
                               ["--split", split, "--operations", op, "--conditions", condition],
                               dest / "metrics.json", dest)
            stage = f"{split}_summary"
            state("running", stage)
            summary = OUTPUT / f"summary_mixed_{split}_v0_1.json"
            resume.run("mixed", stage, "summarize_mixed_sft_v0_1.py", ["--split", split], summary)
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
