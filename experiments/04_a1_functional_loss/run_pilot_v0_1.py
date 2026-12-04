#!/usr/bin/env python3
"""Run the A1 pilot after the prior GPU supervisor and other GPU processes finish."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_pilot_v0_1.json"
ADDENDUM = ROOT / "configs/training/a1_pilot_addendum_v0_1.json"
PRIORS = (
    ("strong_ai", ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1/state.json",
     "run_strong_ai_after_nlft_v0_1.py"),
    ("continued_sft_dpo", ROOT / "outputs/experiments/continued_dpo_from_sft_v0_1/run_control_v0_1/state.json",
     "run_continued_dpo_after_queue_v0_1.py"),
    ("expanded_skill", ROOT / "outputs/experiments/expanded_skill_composition_v0_1/run_control_v0_1/state.json",
     "run_expanded_skill_after_queue_v0_1.py"),
)


def state(control, status, stage, detail=None):
    record = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = control / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, control / "state.json")
    print("A1_CONTROL", json.dumps(record, ensure_ascii=False), flush=True)


def prior_supervisor_active():
    active_any, details = False, {}
    for name, path, expected in PRIORS:
        if not path.exists():
            details[name] = "state not present"
            continue
        prior = json.loads(path.read_text(encoding="utf8"))
        pid = prior.get("pid")
        command_path = Path(f"/proc/{pid}/cmdline") if isinstance(pid, int) else None
        try:
            command = command_path.read_bytes().replace(b"\0", b" ").decode("utf8", "replace") if command_path else ""
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            command = ""
        active = expected in command
        if not active and prior.get("status") in ("running", "waiting"):
            raise RuntimeError(f"Prior supervisor {name} is nonterminal but its process is absent; inspect before A1")
        active_any = active_any or active
        details[name] = {"status": prior.get("status"), "stage": prior.get("stage"), "active": active}
    return active_any, details


def gpu_busy():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    return bool(result.stdout.strip())


def wait_gpu(control, stage, require_prior):
    free_checks = 0
    while free_checks < 3:
        active, prior_stage = prior_supervisor_active() if require_prior else (False, "already completed")
        occupied = gpu_busy()
        if active or occupied:
            free_checks = 0
            state(control, "waiting", stage, {"prior_supervisor_active": active, "prior_stage": prior_stage,
                "gpu_compute_processes_present": occupied})
            time.sleep(30)
        else:
            free_checks += 1
            if free_checks < 3:
                time.sleep(10)


def execute(control, cfg, name, filename, method, marker):
    if marker.exists():
        value = json.loads(marker.read_text(encoding="utf8"))
        script_key = "train_script_sha256" if filename.startswith("train_") else "eval_script_sha256"
        if (value.get("status") != "complete" or value.get("config_sha256") != sha(CONFIG)
                or value.get("loss_addendum_sha256") != sha(ADDENDUM) or value.get(script_key) != sha(HERE / filename)):
            raise ValueError(f"Existing result differs from frozen configuration or script: {marker}")
        print("A1_REUSE", name, flush=True)
        return
    wait_gpu(control, name, require_prior=False)
    log_path = control / (name + ".log")
    if log_path.exists():
        raise FileExistsError(f"Stage log already exists; preserve it before any restart: {log_path}")
    state(control, "running", name)
    with log_path.open("x", encoding="utf8", buffering=1) as log:
        result = subprocess.run([sys.executable, "-u", str(HERE / filename), "--method", method],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; inspect {log_path}")
    if not marker.exists() or json.loads(marker.read_text(encoding="utf8")).get("status") != "complete":
        raise RuntimeError(f"{name} produced no complete result")
    print("A1_STAGE_COMPLETE", name, flush=True)


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    output = ROOT / cfg["output_dir"]
    control = output / "run_control_v0_1"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another A1 pilot supervisor is active") from error
    stage = "waiting_for_prior_experiment_and_gpu"
    try:
        manifest = json.loads((output / "data/manifest.json").read_text(encoding="utf8"))
        if manifest.get("status") != "complete" or manifest.get("config_sha256") != sha(CONFIG):
            raise ValueError("Data are missing or configuration hash changed")
        audit = json.loads((output / "data_audit_v0_1/audit.json").read_text(encoding="utf8"))
        if (audit.get("status") != "complete" or audit.get("data_manifest_sha256") != sha(output / "data/manifest.json")
                or audit.get("audit_script_sha256") != sha(HERE / "audit_data_v0_1.py")):
            raise ValueError("Program audit is missing, failed or does not match the current data")
        addendum = json.loads(ADDENDUM.read_text(encoding="utf8"))
        if addendum.get("base_config_sha256") != sha(CONFIG) or addendum.get("data_manifest_sha256") != sha(output / "data/manifest.json"):
            raise ValueError("Loss addendum does not match the data and base config")
        preflight = json.loads((output / "preflight_variants_cpu_v0_2/result.json").read_text(encoding="utf8"))
        if (preflight.get("status") != "complete" or preflight.get("config_sha256") != sha(CONFIG)
                or preflight.get("loss_addendum_sha256") != sha(ADDENDUM)
                or preflight.get("training_script_sha256") != sha(HERE / "train_v0_1.py")
                or preflight.get("data_manifest_sha256") != sha(output / "data/manifest.json")):
            raise ValueError("Variant preflight is missing, failed or does not match the frozen implementation")
        state(control, "waiting", stage)
        wait_gpu(control, stage, require_prior=True)
        for method in ("F0", "A1", "F1", "A1T", "F1T", "A1G"):
            stage = "train_" + method
            execute(control, cfg, stage, "train_v0_1.py", method, output / "adapters" / method / "result.json")
            stage = "evaluate_" + method
            execute(control, cfg, stage, "evaluate_v0_1.py", method, output / "evaluation" / method / "metrics.json")
        for method in ("BASE", "BASE_SKILL"):
            stage = "evaluate_" + method
            execute(control, cfg, stage, "evaluate_v0_1.py", method, output / "evaluation" / method / "metrics.json")
        stage = "summarize"
        summary = output / "summary_candidate_validation_v0_1.json"
        if not summary.exists():
            state(control, "running", stage)
            log_path = control / (stage + ".log")
            with log_path.open("x", encoding="utf8", buffering=1) as log:
                result = subprocess.run([sys.executable, "-u", str(HERE / "summarize_v0_1.py")],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not summary.exists() or json.loads(summary.read_text(encoding="utf8")).get("status") != "complete":
                raise RuntimeError(f"Summarization failed with exit {result.returncode}; inspect {log_path}")
        state(control, "complete", "all")
    except Exception as error:
        state(control, "failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
