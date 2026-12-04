#!/usr/bin/env python3
"""Run the larger four-function comparison after prior GPU jobs finish."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONTROL = OUTPUT / "run_control_v0_2"
PREVIOUS = ROOT / "outputs/experiments/scale_four_operations_v0_1/prompt_parity_control_v0_1/state.json"
OPS = ("produce", "judge", "choose", "change")


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("LARGER_CONTROL", json.dumps(value), flush=True)


def complete(path, statuses=("complete",)):
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf8"))
    if value.get("status") not in statuses:
        raise ValueError(f"Unexpected status for {path}: {value.get('status')}")
    return True


def preserve(path, name):
    if not path.exists():
        return
    if not path.resolve().is_relative_to(OUTPUT.resolve()):
        raise ValueError("Partial artifact is outside the larger run")
    archive = OUTPUT / "interrupted"
    archive.mkdir(parents=True, exist_ok=True)
    target = archive / f"{time.strftime('%Y%m%dT%H%M%S')}_{name}_{uuid.uuid4().hex[:8]}"
    os.rename(path, target)
    print("LARGER_PRESERVED_PARTIAL", path, target, flush=True)


def run(stage, script, args, result, dest=None, statuses=("complete",)):
    if complete(result, statuses):
        print("LARGER_REUSE", stage, flush=True)
        return
    if dest is not None:
        preserve(dest, stage)
    state("running", stage)
    completed = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if completed.returncode:
        raise RuntimeError(f"{stage} returned {completed.returncode}")
    if not complete(result, statuses):
        raise RuntimeError(f"Expected completed result missing: {result}")


def job(op, label, name, args, result, dest=None, statuses=("complete",)):
    run(f"{op}_{label}", "run_larger_job_v0_3.py", [name, "--operation", op, *args], result, dest, statuses)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A larger-run supervisor already holds the lock")
    stage = "waiting_for_prior_gpu_jobs"
    try:
        state("waiting", stage)
        while True:
            prior = json.loads(PREVIOUS.read_text(encoding="utf8")) if PREVIOUS.exists() else {}
            if prior.get("status") == "complete":
                break
            if prior.get("status") == "failed":
                raise RuntimeError(f"A preceding GPU job failed: {prior.get('detail')}")
            time.sleep(30)
        if not complete(OUTPUT / "data/manifest.json") or not complete(OUTPUT / "pair_data/manifest.json"):
            raise ValueError("Larger data or pair view is not ready")
        for op in OPS:
            stage = f"{op}_sft"
            dest = OUTPUT / "adapters" / op / "sft"
            job(op, "sft", "sft", [], dest / "result.json", dest)
            for condition in ("sft", "sft_skill"):
                dest = OUTPUT / "evaluation" / op / condition
                job(op, "eval_" + condition, "evaluate_main", ["--conditions", condition], dest / "metrics.json", dest)
            dest = OUTPUT / "nlft_data" / op
            job(op, "feedback", "build_feedback", [], dest / "manifest.json", dest)
            for method in ("nlft_matched_sft", "nlft_auto"):
                dest = OUTPUT / "adapters" / op / method
                job(op, method, "nlft", ["--method", method], dest / "result.json", dest)
                dest = OUTPUT / "evaluation" / op / method
                job(op, "eval_" + method, "evaluate_methods", ["--methods", method], dest / "metrics.json", dest)
            for method in ("pair_sft", "pair_dpo"):
                dest = OUTPUT / "adapters" / op / method
                job(op, method, "pairs", ["--method", method], dest / "result.json", dest)
                dest = OUTPUT / "evaluation" / op / method
                job(op, "eval_" + method, "evaluate_methods", ["--methods", method], dest / "metrics.json", dest)
            for method in ("rule_rl_sft", "rule_rl"):
                dest = OUTPUT / "adapters" / op / method
                job(op, method, "rule_rl", ["--method", method], dest / "result.json", dest)
                dest = OUTPUT / "evaluation" / op / method
                job(op, "eval_" + method, "evaluate_methods", ["--methods", method], dest / "metrics.json", dest)
            dest = OUTPUT / f"local_ai_judge_{op}"
            job(op, "ai_judge", "ai_judge", [], dest / "metrics.json", dest)
            dest = OUTPUT / f"local_ai_reward_{op}"
            job(op, "ai_reward", "ai_reward", [], dest / "result.json", dest, ("complete", "insufficient_data"))
            gate = dest / "rl_gate.json"; adapter = OUTPUT / "adapters" / op / "ai_rl"
            if not gate.exists() and not (adapter / "result.json").exists():
                preserve(adapter, f"{op}_ai_rl")
                state("running", f"{op}_ai_rl")
                completed = subprocess.run([sys.executable, "-u", str(HERE / "run_larger_job_v0_3.py"),
                    "ai_rl", "--operation", op], cwd=ROOT)
                if completed.returncode:
                    raise RuntimeError(f"AI RL failed for {op}: {completed.returncode}")
            if complete(adapter / "result.json"):
                dest = OUTPUT / "evaluation" / op / "ai_rl"
                job(op, "eval_ai_rl", "evaluate_ai", [], dest / "metrics.json", dest)
            elif not complete(gate, ("not_run",)):
                raise ValueError(f"AI policy neither completed nor recorded a failed gate: {op}")
        stage = "validation_summary"
        run(stage, "summarize_larger_v0_2.py", ["--split", "candidate_validation"], OUTPUT / "summary_candidate_validation_v0_2.json")
        stage = "freeze_final"
        dest = OUTPUT / "final_data"
        run(stage, "freeze_larger_test_v0_2.py", [], dest / "manifest.json", dest)
        frozen = json.loads((dest / "manifest.json").read_text(encoding="utf8"))
        for op in OPS:
            for condition in frozen["conditions_by_operation"][op]:
                stage = f"final_{op}_{condition}"
                dest = OUTPUT / "final_results/evaluation" / op / condition
                run(stage, "eval_larger_test_v0_2.py", ["--operation", op, "--condition", condition], dest / "metrics.json", dest)
        stage = "final_summary"
        run(stage, "summarize_larger_v0_2.py", ["--split", "final_test"], OUTPUT / "summary_final_test_v0_2.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
