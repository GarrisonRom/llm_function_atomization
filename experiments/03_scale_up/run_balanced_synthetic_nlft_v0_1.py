#!/usr/bin/env python3
"""Run the post-hoc NLFT stress test after the existing single-GPU queue."""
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
OUTPUT = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
CONTROL = OUTPUT / "run_control_v0_1"
PREVIOUS = ROOT / "outputs/experiments/scale_four_operations_v0_1/prompt_parity_control_v0_1/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("BALANCED_CONTROL", json.dumps(value), flush=True)


def complete(path):
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf8"))
    if value.get("status") != "complete":
        raise ValueError(f"Unexpected result status: {path}")
    return True


def run(stage, script, arguments, marker, destination=None):
    if complete(marker):
        print("BALANCED_REUSE", stage, flush=True)
        return
    if destination is not None and destination.exists():
        if not destination.resolve().is_relative_to(OUTPUT.resolve()):
            raise ValueError("Partial artifact is outside the balanced experiment")
        archive = OUTPUT / "interrupted"
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{stage}_{uuid.uuid4().hex[:8]}"
        os.rename(destination, target)
        print("BALANCED_PRESERVED_PARTIAL", destination, target, flush=True)
    state("running", stage)
    result = subprocess.run([sys.executable, "-u", str(HERE / script), *arguments], cwd=ROOT)
    if result.returncode or not complete(marker):
        raise RuntimeError(f"{stage} failed with exit {result.returncode} or did not produce a complete marker")


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another balanced experiment supervisor holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        if not complete(OUTPUT / "manifest.json"):
            raise ValueError("Balanced dataset is not complete")
        state("waiting", stage)
        while True:
            prior = json.loads(PREVIOUS.read_text(encoding="utf8")) if PREVIOUS.exists() else {}
            if prior.get("status") == "complete":
                break
            if prior.get("status") == "failed":
                raise RuntimeError(f"A preceding experiment failed: {prior.get('detail')}")
            time.sleep(30)
        for operation in ("produce", "judge", "choose", "change"):
            for method in ("nlft_matched_sft", "nlft_auto"):
                stage = f"{operation}_{method}"
                dest = OUTPUT / "adapters" / operation / method
                run(stage, "train_balanced_synthetic_nlft_v0_1.py", ["--operation", operation, "--method", method],
                    dest / "result.json", dest)
                stage = f"{operation}_evaluate_{method}"
                dest = OUTPUT / "evaluation" / operation / method
                run(stage, "eval_balanced_synthetic_nlft_v0_1.py", ["--operation", operation, "--methods", method],
                    dest / "metrics.json", dest)
        stage = "summary"
        run(stage, "summarize_balanced_synthetic_nlft_v0_1.py", [], OUTPUT / "summary_candidate_validation_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
