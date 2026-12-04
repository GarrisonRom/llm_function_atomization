#!/usr/bin/env python3
"""Run a gated synthetic-candidate AI-feedback addendum after the GPU queue."""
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
OUTPUT = ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1"
BALANCED = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONTROL = OUTPUT / "run_control_v0_1"
PREVIOUS = ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1/run_control_v0_1/state.json"
PROTOCOL = HERE / "strong_ai_feedback_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("STRONG_AI_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def complete(path, statuses=("complete",)):
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf8"))
    if value.get("status") not in statuses:
        raise ValueError(f"Unexpected status for {path}: {value.get('status')}")
    return True


def link_directory(link, target):
    if not target.is_dir():
        raise ValueError(f"Missing input directory: {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError(f"Existing link targets a different directory: {link}")
        return
    if link.exists():
        raise FileExistsError(link)
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)


def setup():
    for path in (BALANCED / "manifest.json", LARGER / "data/manifest.json", LARGER / "pair_data/manifest.json"):
        if not complete(path):
            raise ValueError(f"Missing or incomplete data manifest: {path}")
    for name, target in (("nlft_data", BALANCED / "nlft_data"), ("data", BALANCED / "data"),
                         ("pair_data", LARGER / "pair_data")):
        link_directory(OUTPUT / name, target)
    for op in OPS:
        for method in ("sft", "rule_rl_sft"):
            target = LARGER / "adapters" / op / method
            if not complete(target / "result.json"):
                raise ValueError(f"Missing starting or comparator adapter: {target}")
            link_directory(OUTPUT / "adapters" / op / method, target)
    payload = {"status": "complete", "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
               "balanced_manifest_sha256": hashlib.sha256((BALANCED / "manifest.json").read_bytes()).hexdigest(),
               "larger_pair_manifest_sha256": hashlib.sha256((LARGER / "pair_data/manifest.json").read_bytes()).hexdigest(),
               "input_directories_are_links": True,
               "note": "Outputs are isolated; the pipeline only reads linked inputs and starting/comparator adapters. Links themselves do not enforce read-only permissions."}
    marker = OUTPUT / "input_manifest.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf8")) != payload:
            raise ValueError("Existing input manifest differs")
    else:
        with marker.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def preserve(path, stage):
    if not path.exists():
        return
    if path.is_symlink() or not path.resolve().is_relative_to(OUTPUT.resolve()):
        raise ValueError(f"Refusing to move linked or external artifact: {path}")
    archive = OUTPUT / "interrupted"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{stage}_{uuid.uuid4().hex[:8]}"
    os.rename(path, target)
    print("STRONG_AI_PRESERVED_PARTIAL", path, target, flush=True)


def run(stage, script, args, marker, destination=None, statuses=("complete",)):
    if complete(marker, statuses):
        print("STRONG_AI_REUSE", stage, flush=True)
        return
    if destination is not None:
        preserve(destination, stage)
    state("running", stage)
    result = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if result.returncode or not complete(marker, statuses):
        raise RuntimeError(f"{stage} failed with exit {result.returncode} or produced no complete marker")


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    except BlockingIOError:
        raise RuntimeError("Another balanced AI supervisor holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        state("waiting", stage)
        while True:
            prior = json.loads(PREVIOUS.read_text(encoding="utf8")) if PREVIOUS.exists() else {}
            if prior.get("status") in ("complete", "failed"):
                previous_pid = prior.get("pid")
                previous_cmd = Path(f"/proc/{previous_pid}/cmdline") if isinstance(previous_pid, int) else None
                try:
                    command = previous_cmd.read_bytes().replace(b"\0", b" ").decode("utf8", "replace") if previous_cmd else ""
                except (FileNotFoundError, ProcessLookupError):
                    command = ""
                if 'run_nlft_upstream_after_ai_v0_1.py' in command:
                    time.sleep(1)
                    continue
                print("INDEPENDENT_PREDECESSOR_TERMINATED", 'AUTHOR_NLFT', json.dumps(prior, ensure_ascii=False), flush=True)
                break
            pid = prior.get("pid")
            if prior.get("status") in ("running", "waiting") and isinstance(pid, int) and not Path(f"/proc/{pid}").exists():
                raise RuntimeError(f"Previous supervisor {pid} disappeared with stale state")
            time.sleep(30)
        if not complete(LARGER / "run_control_v0_2/state.json"):
            raise ValueError("The larger experiment is not complete")
        stage = "setup"
        state("running", stage)
        setup()
        download = ROOT / "models/base/qwen3_8b_download_control_v0_1/state.json"
        stage = "waiting_for_checkpoint"
        state("waiting", stage)
        while True:
            value = json.loads(download.read_text(encoding="utf8")) if download.exists() else {}
            if value.get("status") == "complete":
                break
            if value.get("status") == "failed":
                raise RuntimeError(f"Qwen3-8B download failed: {value.get('detail')}")
            pid = value.get("pid")
            if value.get("status") == "running" and isinstance(pid, int) and not Path(f"/proc/{pid}").exists():
                raise RuntimeError(f"Download process {pid} disappeared with stale state")
            time.sleep(30)
        manifest = ROOT / "models/base/qwen3_8b_download_control_v0_1/manifest.json"
        value = json.loads(manifest.read_text(encoding="utf8"))
        if value.get("status") != "complete" or value.get("revision") != "b968826d9c46dd6066d109eabc6255188de91218":
            raise ValueError("Qwen3-8B checkpoint manifest is incomplete or has the wrong revision")
        link_directory(OUTPUT / "natural/nlft_data", ROOT / "outputs/experiments/scale_four_operations_v0_1/nlft_data")
        for op in OPS:
            stage = f"{op}_natural_judge"
            dest = OUTPUT / "natural" / f"local_ai_judge_{op}"
            run(stage, "run_strong_ai_job_v0_1.py", ["judge", "--operation", op, "--scope", "natural"],
                dest / "metrics.json", dest)
            stage = f"{op}_natural_compare"
            run(stage, "compare_strong_natural_judges_v0_1.py", ["--operation", op], dest / "comparison_v0_1.json")
        for op in OPS:
            stage = f"{op}_judge"
            judge = OUTPUT / f"local_ai_judge_{op}"
            run(stage, "run_strong_ai_job_v0_1.py", ["judge", "--operation", op], judge / "metrics.json", judge)
            stage = f"{op}_judge_gate"
            run(stage, "strong_ai_judge_gate_v0_1.py", ["--operation", op], judge / "judge_gate.json")
            gate = json.loads((judge / "judge_gate.json").read_text(encoding="utf8"))
            if not gate["passed"]:
                print("STRONG_AI_SKIP", op, "judge gate failed", json.dumps(gate["checks"]), flush=True)
                continue
            reward = OUTPUT / f"local_ai_reward_{op}"
            stage = f"{op}_reward"
            run(stage, "run_strong_ai_job_v0_1.py", ["reward", "--operation", op], reward / "result.json", reward,
                ("complete", "insufficient_data"))
            policy = OUTPUT / "adapters" / op / "ai_rl"
            marker = reward / "rl_gate.json"
            if not (policy / "result.json").exists() and not marker.exists():
                stage = f"{op}_policy"
                preserve(policy, stage)
                state("running", stage)
                result = subprocess.run([sys.executable, "-u", str(HERE / "run_strong_ai_job_v0_1.py"),
                                         "policy", "--operation", op], cwd=ROOT)
                if result.returncode:
                    raise RuntimeError(f"{stage} failed with exit {result.returncode}")
            if complete(policy / "result.json"):
                stage = f"{op}_evaluate"
                dest = OUTPUT / "evaluation" / op / "ai_rl"
                run(stage, "run_strong_ai_job_v0_1.py", ["evaluate", "--operation", op], dest / "metrics.json", dest)
            elif not complete(marker, ("not_run",)):
                raise ValueError(f"AI policy neither completed nor recorded a failed reward gate: {op}")
        stage = "summary"
        run(stage, "summarize_strong_ai_feedback_v0_1.py", [], OUTPUT / "summary_candidate_validation_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
