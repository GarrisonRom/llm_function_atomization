#!/usr/bin/env python3
"""Queue a development-only same-start SFT/DPO contrast on one GPU."""
from __future__ import annotations

import fcntl
import hashlib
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
OUTPUT = ROOT / "outputs/experiments/continued_dpo_from_sft_v0_1"
CONTROL = OUTPUT / "run_control_v0_1"
PRIOR = ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1/state.json"
LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2/run_control_v0_2/state.json"
PROTOCOL = HERE / "continued_dpo_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")
METHODS = ("continued_pair_sft", "continued_pair_dpo")


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    temp = CONTROL / f"state.{os.getpid()}.tmp"
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(temp, CONTROL / "state.json")
    print("CONTINUED_PAIR_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def complete(path):
    if not path.exists():
        return False
    if json.loads(path.read_text(encoding="utf8")).get("status") != "complete":
        raise ValueError(f"Unexpected marker status: {path}")
    return True


def preserve(path, label):
    if not path.exists():
        return
    if path.is_symlink() or not path.resolve().is_relative_to(OUTPUT.resolve()):
        raise ValueError(f"Refusing to move linked or external path: {path}")
    archive = OUTPUT / "interrupted"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{label}_{uuid.uuid4().hex[:8]}"
    os.rename(path, target)
    print("CONTINUED_PAIR_PRESERVED_PARTIAL", path, target, flush=True)


def run(stage, script, args, marker, destination=None):
    if complete(marker):
        print("CONTINUED_PAIR_REUSE", stage, flush=True)
        return
    if destination is not None:
        preserve(destination, stage)
    state("running", stage)
    child = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if child.returncode or not complete(marker):
        raise RuntimeError(f"{stage} failed with exit {child.returncode} or produced no completed marker")


def process_command(pid):
    path = Path(f"/proc/{pid}/cmdline")
    try:
        return path.read_bytes().replace(b"\0", b" ").decode("utf8", "replace")
    except (FileNotFoundError, ProcessLookupError):
        return ""


def gpu_busy():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another continued DPO supervisor already holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        state("waiting", stage)
        while True:
            previous = json.loads(PRIOR.read_text(encoding="utf8")) if PRIOR.exists() else {}
            status = previous.get("status")
            pid = previous.get("pid")
            command = process_command(pid) if isinstance(pid, int) else ""
            belongs = "run_strong_ai_after_nlft_v0_1.py" in command
            if status in ("complete", "failed") and not belongs:
                break
            if status in ("waiting", "running") and isinstance(pid, int) and not belongs:
                raise RuntimeError("Previous supervisor has a stale active state")
            time.sleep(30)
        if not complete(LARGER):
            raise ValueError("The larger v0.2 experiment is not complete")
        stage = "waiting_for_idle_gpu"
        state("waiting", stage, {"preceding_strong_ai_status": status,
                                 "preceding_strong_ai_detail": previous.get("detail")})
        while gpu_busy():
            time.sleep(30)
        marker = OUTPUT / "input_manifest.json"
        info = {"status": "complete", "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                "larger_state_sha256": hashlib.sha256(LARGER.read_bytes()).hexdigest(),
                "prior_strong_ai_status": status, "prior_strong_ai_detail": previous.get("detail"),
                "note": "A failed independent 8B experiment does not invalidate this SFT/DPO contrast."}
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf8")) != info:
                raise ValueError("Existing input manifest differs")
        else:
            with marker.open("x", encoding="utf8", newline="\n") as handle:
                json.dump(info, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        for op in OPS:
            for method in METHODS:
                stage = f"{op}_{method}_train"
                dest = OUTPUT / "adapters" / op / method
                run(stage, "train_continued_dpo_v0_1.py", ["--operation", op, "--method", method],
                    dest / "result.json", dest)
                stage = f"{op}_{method}_validation"
                dest = OUTPUT / "evaluation" / op / method
                run(stage, "eval_continued_dpo_v0_1.py", ["--operation", op, "--method", method],
                    dest / "metrics.json", dest)
        stage = "summary_candidate_validation"
        run(stage, "summarize_continued_dpo_v0_1.py", [], OUTPUT / "summary_candidate_validation_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
