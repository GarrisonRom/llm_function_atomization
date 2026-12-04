#!/usr/bin/env python3
"""Prepare a blinded human queue as soon as all four local AI judgments exist."""
import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import resume_scale_validation_v0_2 as resume

OUTPUT = resume.OUTPUT
CONTROL = OUTPUT / "human_review_control_v0_1"
PRIMARY = OUTPUT / "run_control_v0_2/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("REVIEW_CONTROL", json.dumps(value), flush=True)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A review supervisor already holds the lock")
    stage = "waiting_for_ai_judgments"
    try:
        state("waiting", stage)
        while True:
            if all((OUTPUT / f"local_ai_judge_{op}/metrics.json").exists() for op in resume.OPS):
                break
            primary = json.loads(PRIMARY.read_text(encoding="utf8")) if PRIMARY.exists() else {}
            if primary.get("status") == "failed":
                raise RuntimeError(f"Primary run failed: {primary.get('detail')}")
            time.sleep(30)
        stage = "building"
        state("running", stage)
        dest = OUTPUT / "human_review_sample_v0_1"
        resume.run("all", "human_review_queue", "build_human_review_sample_v0_1.py", [], dest / "manifest.json", dest)
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
