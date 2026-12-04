#!/usr/bin/env python3
"""Queue the Qwen author-style NLFT objective after the prior GPU jobs."""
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

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "experiments/03_scale_up"
OUT = ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1"
BALANCED = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
AI = ROOT / "outputs/experiments/balanced_synthetic_ai_feedback_v0_1/run_control_v0_1/state.json"
CONTROL = OUT / "run_control_v0_1"
PROTOCOL = HERE / "nlft_upstream_objective_protocol_v0_1.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("NLFT_UPSTREAM_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def complete(path):
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf8"))
    if value.get("status") != "complete":
        raise ValueError(f"Unexpected result status: {path}")
    return True


def setup():
    for name in ("nlft_data", "data"):
        target = BALANCED / name
        link = OUT / name
        if not target.is_dir():
            raise ValueError(f"Missing input directory: {target}")
        if link.is_symlink():
            if link.resolve(strict=True) != target.resolve(strict=True):
                raise ValueError(f"Input link differs: {link}")
        elif link.exists():
            raise FileExistsError(link)
        else:
            link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    info = {"status": "complete", "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "balanced_manifest_sha256": hashlib.sha256((BALANCED / "manifest.json").read_bytes()).hexdigest(),
            "note": "The pipeline reads linked data; symlinks do not enforce read-only permissions."}
    marker = OUT / "input_manifest.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf8")) != info:
            raise ValueError("Input manifest differs")
    else:
        with marker.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(info, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def preserve(path, stage):
    if not path.exists():
        return
    if path.is_symlink() or not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(f"Refusing to move linked or external path: {path}")
    archive = OUT / "interrupted"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{stage}_{uuid.uuid4().hex[:8]}"
    os.rename(path, target)
    print("NLFT_UPSTREAM_PRESERVED_PARTIAL", path, target, flush=True)


def run(stage, script, args, marker, destination=None):
    if complete(marker):
        print("NLFT_UPSTREAM_REUSE", stage, flush=True)
        return
    if destination is not None:
        preserve(destination, stage)
    state("running", stage)
    child = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if child.returncode or not complete(marker):
        raise RuntimeError(f"{stage} failed with exit {child.returncode} or has no completed marker")


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    except BlockingIOError:
        raise RuntimeError("Another NLFT upstream supervisor holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        state("waiting", stage)
        while True:
            prior = json.loads(AI.read_text(encoding="utf8")) if AI.exists() else {}
            if prior.get("status") in ("complete", "failed"):
                previous_pid = prior.get("pid")
                previous_cmd = Path(f"/proc/{previous_pid}/cmdline") if isinstance(previous_pid, int) else None
                try:
                    command = previous_cmd.read_bytes().replace(b"\0", b" ").decode("utf8", "replace") if previous_cmd else ""
                except (FileNotFoundError, ProcessLookupError):
                    command = ""
                if 'run_balanced_synthetic_ai_feedback_v0_1.py' in command:
                    time.sleep(1)
                    continue
                print("INDEPENDENT_PREDECESSOR_TERMINATED", 'AI', json.dumps(prior, ensure_ascii=False), flush=True)
                break
            pid = prior.get("pid")
            if prior.get("status") in ("running", "waiting") and isinstance(pid, int) and not Path(f"/proc/{pid}").exists():
                raise RuntimeError(f"Previous supervisor {pid} disappeared with stale state")
            time.sleep(30)
        if not complete(BALANCED / "run_control_v0_1/state.json"):
            raise ValueError("The balanced NLFT experiment is not complete")
        audit = json.loads((OUT / "tensor_wrapper_audit_v0_1.json").read_text(encoding="utf8"))
        if audit.get("status") != "complete" or not audit.get("passed"):
            raise ValueError("The author-style tensor diagnostic did not pass")
        stage = "setup"
        state("running", stage)
        setup()
        for op in ("produce", "judge", "choose", "change"):
            stage = f"{op}_train"
            dest = OUT / "adapters" / op / "nlft_auto"
            run(stage, "run_nlft_upstream_job_v0_1.py", ["train", "--operation", op], dest / "result.json", dest)
            stage = f"{op}_evaluate"
            dest = OUT / "evaluation" / op / "nlft_auto"
            run(stage, "run_nlft_upstream_job_v0_1.py", ["evaluate", "--operation", op], dest / "metrics.json", dest)
        stage = "summary"
        run(stage, "summarize_nlft_upstream_v0_1.py", [], OUT / "summary_candidate_validation_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
