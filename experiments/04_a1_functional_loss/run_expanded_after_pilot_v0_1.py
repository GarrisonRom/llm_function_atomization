#!/usr/bin/env python3
"""Queue the expanded A1 development evaluation behind the existing pilot."""
from __future__ import annotations

import fcntl
import importlib.metadata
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
from expanded_common_v0_1 import CONFIG, load_development, read_cfg


def state(control, status, stage, detail=None):
    obj = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pending = control / f"state.{os.getpid()}.tmp"
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(pending, control / "state.json")
    print("A1_EXPANDED_CONTROL", json.dumps(obj, ensure_ascii=False), flush=True)


def pilot_status(cfg):
    path = ROOT / cfg["pilot_experiment"] / "run_control_v0_1/state.json"
    obj = json.loads(path.read_text(encoding="utf8"))
    if obj.get("status") == "complete":
        return obj
    if obj.get("status") not in ("running", "waiting"):
        raise RuntimeError(f"A1 pilot did not complete: {obj.get('status')}/{obj.get('stage')}")
    pid = obj.get("pid")
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8", "replace")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        command = ""
    if "run_pilot_v0_1.py" not in command:
        raise RuntimeError("Pilot state is nonterminal but the expected supervisor is absent")
    return obj


def gpu_busy():
    info = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True, timeout=15)
    return bool(info.stdout.strip())


def wait_gpu(control, stage):
    clear = 0
    while clear < 3:
        if gpu_busy():
            clear = 0
            state(control, "waiting", stage, {"gpu_compute_processes_present": True})
            time.sleep(30)
        else:
            clear += 1
            if clear < 3:
                time.sleep(10)


def dependency_hashes(cfg):
    names = ["configs/training/a1_expanded_evaluation_v0_1.json", "configs/training/a1_pilot_v0_1.json",
        "configs/training/a1_pilot_addendum_v0_1.json", "experiments/04_a1_functional_loss/build_data_v0_1.py",
        "experiments/04_a1_functional_loss/train_v0_1.py", "experiments/04_a1_functional_loss/evaluate_v0_1.py",
        "experiments/04_a1_functional_loss/audit_data_v0_1.py", "experiments/04_a1_functional_loss/expanded_common_v0_1.py",
        "experiments/04_a1_functional_loss/evaluate_expanded_v0_1.py", "experiments/04_a1_functional_loss/expanded_statistics_v0_1.py",
        "experiments/04_a1_functional_loss/summarize_expanded_v0_1.py", "experiments/03_scale_up/eval_scale_v0_1.py",
        "experiments/02_adapter_baselines/pilot_train_v0_1.py", "scripts/safe_code_verifier_v0_10.py",
        cfg["source_experiment"] + "/manifest.json", cfg["pilot_experiment"] + "/data/manifest.json",
        cfg["output_dir"] + "/data_audit.json"]
    return {name: sha(ROOT / name) for name in names}


def execute(control, cfg, name, filename, args, marker, locked):
    if dependency_hashes(cfg) != locked:
        raise RuntimeError("Expanded evaluation dependencies changed after lock")
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf8"))
        if old.get("status") != "complete" or old.get("config_sha256") != sha(CONFIG):
            raise ValueError(f"Existing stage marker does not match current protocol: {marker}")
        print("A1_EXPANDED_REUSE", name, flush=True)
        return
    if filename.startswith("evaluate_"):
        wait_gpu(control, name)
    log_path = control / (name + ".log")
    if log_path.exists():
        raise FileExistsError(f"Preserve existing log before restart: {log_path}")
    state(control, "running", name)
    with log_path.open("x", encoding="utf8", buffering=1) as log:
        result = subprocess.run([sys.executable, "-u", str(HERE / filename), *args], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; inspect {log_path}")
    if not marker.exists() or json.loads(marker.read_text(encoding="utf8")).get("status") != "complete":
        raise RuntimeError(f"No complete marker from {name}")
    print("A1_EXPANDED_STAGE_COMPLETE", name, flush=True)


def main():
    cfg = read_cfg()
    output = ROOT / cfg["output_dir"]
    control = output / "run_control_v0_1"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another expanded A1 supervisor is active") from error
    stage = "audit"
    try:
        audit = json.loads((output / "data_audit.json").read_text(encoding="utf8"))
        _, _, metadata = load_development(cfg)
        if audit.get("status") != "complete" or audit.get("data") != metadata:
            raise ValueError("Broader development audit mismatch")
        hashes = dependency_hashes(cfg)
        dependency_record = {"status": "complete", "sha256": hashes,
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
            "limitations": ["This lock does not retrospectively prove model weights were unchanged during the earlier pilot training."]}
        depfile = control / "dependency_lock.json"
        if depfile.exists():
            if json.loads(depfile.read_text(encoding="utf8")) != dependency_record:
                raise ValueError("Prior dependency lock differs")
        else:
            depfile.write_text(json.dumps(dependency_record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        stage = "waiting_for_a1_pilot"
        while True:
            pilot = pilot_status(cfg)
            if pilot.get("status") == "complete":
                break
            state(control, "waiting", stage, {"pilot_status": pilot.get("status"), "pilot_stage": pilot.get("stage")})
            time.sleep(30)
        for method in cfg["methods"]:
            stage = "evaluate_" + method
            execute(control, cfg, stage, "evaluate_expanded_v0_1.py", ["--method", method],
                    output / "evaluation" / method / "metrics.json", hashes)
        stage = "summarize"
        execute(control, cfg, stage, "summarize_expanded_v0_1.py", [],
                output / "summary_candidate_validation_v0_1.json", hashes)
        state(control, "complete", "all")
    except Exception as error:
        state(control, "failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
