#!/usr/bin/env python3
"""Complete CPU-only comparisons after the corresponding model results exist."""
from __future__ import annotations

import fcntl
import json
import os
import time
import traceback

import resume_scale_validation_v0_2 as resume

OUTPUT = resume.OUTPUT
CONTROL = OUTPUT / "postprocess_control_v0_1"
PRIMARY = OUTPUT / "run_control_v0_2/state.json"
MIXED = OUTPUT / "mixed_run_control_v0_1/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("POSTPROCESS_CONTROL", json.dumps(value), flush=True)


def wait_for(path, label):
    state("waiting", label)
    while True:
        value = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        if value.get("status") == "complete":
            return
        if value.get("status") == "failed":
            raise RuntimeError(f"{label} failed and must be resumed first: {value.get('detail')}")
        time.sleep(30)


def judge_diagnostics(split):
    root = OUTPUT if split == "candidate_validation" else OUTPUT / "final_results"
    for folder in sorted((root / "evaluation/judge").glob("*")):
        if not (folder / "predictions.jsonl").exists():
            continue
        dest = OUTPUT / "judge_relaxed_diagnostic" / split / folder.name
        resume.run("judge", f"relaxed_{split}_{folder.name}", "diagnose_judge_relaxed_v0_1.py",
                   ["--split", split, "--conditions", folder.name], dest / "metrics.json", dest)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A postprocessor already holds the lock")
    stage = "primary"
    try:
        wait_for(PRIMARY, stage)
        for split in ("candidate_validation", "final_test"):
            stage = f"initial_{split}"
            state("running", stage)
            dest = OUTPUT / "program_only" / split
            resume.run("all", f"program_{split}", "eval_program_only_v0_1.py", ["--split", split],
                       dest / "metrics.json", dest)
            paired = OUTPUT / f"paired_{split}_v0_1.json"
            resume.run("all", f"paired_{split}", "summarize_paired_v0_1.py", ["--split", split], paired)
            judge_diagnostics(split)
        stage = "mixed"
        wait_for(MIXED, stage)
        for split in ("candidate_validation", "final_test"):
            stage = f"complete_{split}"
            state("running", stage)
            judge_diagnostics(split)
            dest = OUTPUT / "program_only" / split / "comparison.json"
            resume.run("all", f"program_comparison_{split}", "summarize_program_only_v0_1.py", ["--split", split], dest)
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
