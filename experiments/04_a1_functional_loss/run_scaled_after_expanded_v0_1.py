#!/usr/bin/env python3
"""Run the larger A1 comparison after the earlier GPU queue has completed."""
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
from scaled_common_v0_1 import CONFIG, config


def state(control, status, stage, detail=None):
    obj = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pending = control / f"state.{os.getpid()}.tmp"
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(pending, control / "state.json")
    print("A1_SCALED_CONTROL", json.dumps(obj, ensure_ascii=False), flush=True)


def upstream_status(cfg):
    ecfg = json.loads((ROOT / cfg["expanded_config"]).read_text(encoding="utf8"))
    path = ROOT / ecfg["output_dir"] / "run_control_v0_1/state.json"
    obj = json.loads(path.read_text(encoding="utf8"))
    if obj.get("status") == "complete":
        return obj
    if obj.get("status") not in ("running", "waiting"):
        raise RuntimeError(f"Earlier expanded evaluation failed: {obj.get('status')}/{obj.get('stage')}")
    try:
        cmdline = Path(f"/proc/{obj['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8", "replace")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        cmdline = ""
    if "run_expanded_after_pilot_v0_1.py" not in cmdline:
        raise RuntimeError("Earlier expanded supervisor is absent while its state is nonterminal")
    return obj


def gpu_busy():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    return bool(result.stdout.strip())


def wait_gpu(control, stage):
    consecutive = 0
    while consecutive < 3:
        if gpu_busy():
            consecutive = 0
            state(control, "waiting", stage, {"gpu_compute_processes_present": True})
            time.sleep(30)
        else:
            consecutive += 1
            if consecutive < 3:
                time.sleep(5)


def dependencies(cfg):
    data_cfg = json.loads((ROOT / cfg["scaled_data_config"]).read_text(encoding="utf8"))
    expanded_cfg = json.loads((ROOT / cfg["expanded_config"]).read_text(encoding="utf8"))
    names = ["configs/training/a1_scaled_experiment_v0_1.json", "configs/training/a1_scaled_gradients_v0_1.json",
        cfg["scaled_data_config"], cfg["expanded_config"],
        "configs/training/a1_pilot_v0_1.json", "configs/training/a1_pilot_addendum_v0_1.json",
        "experiments/04_a1_functional_loss/build_data_v0_1.py", "experiments/04_a1_functional_loss/train_v0_1.py",
        "experiments/04_a1_functional_loss/audit_data_v0_1.py", "experiments/04_a1_functional_loss/evaluate_v0_1.py",
        "experiments/04_a1_functional_loss/evaluate_expanded_v0_1.py", "experiments/04_a1_functional_loss/expanded_common_v0_1.py",
        "experiments/04_a1_functional_loss/expanded_statistics_v0_1.py", "experiments/03_scale_up/eval_scale_v0_1.py",
        "experiments/02_adapter_baselines/pilot_train_v0_1.py", "scripts/safe_code_verifier_v0_10.py",
        "experiments/04_a1_functional_loss/scaled_common_v0_1.py", "experiments/04_a1_functional_loss/preflight_scaled_v0_1.py",
        "experiments/04_a1_functional_loss/gpu_preflight_scaled_v0_1.py", "experiments/04_a1_functional_loss/train_scaled_v0_1.py",
        "experiments/04_a1_functional_loss/evaluate_scaled_v0_1.py", "experiments/04_a1_functional_loss/summarize_scaled_v0_1.py",
        "experiments/04_a1_functional_loss/run_scaled_after_expanded_v0_1.py",
        data_cfg["output_dir"] + "/data/manifest.json", data_cfg["output_dir"] + "/audit_v0_1/audit.json",
        expanded_cfg["source_experiment"] + "/manifest.json", expanded_cfg["pilot_experiment"] + "/data/manifest.json",
        expanded_cfg["output_dir"] + "/data_audit.json", cfg["output_dir"] + "/preflight.json"]
    return {name: sha(ROOT / name) for name in names}


def model_fingerprint(cfg):
    root = ROOT / cfg["base_model"]
    paths = [p for p in sorted(root.iterdir()) if p.is_file() and
             (p.suffix == ".safetensors" or p.name in ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"))]
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("No base-model weight shards found")
    return {p.name: {"sha256": sha(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths}


def check_model_stat(cfg, locked):
    root = ROOT / cfg["base_model"]
    for name, details in locked.items():
        stat = (root / name).stat()
        if stat.st_size != details["size"] or stat.st_mtime_ns != details["mtime_ns"]:
            raise RuntimeError(f"Base model file changed after lock: {name}")


def execute(control, cfg, name, filename, args, marker, locked, model_lock, gpu=True):
    if dependencies(cfg) != locked:
        raise RuntimeError("Experiment dependencies changed after lock")
    check_model_stat(cfg, model_lock)
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf8"))
        if old.get("status") != "complete" or old.get("config_sha256") != sha(CONFIG):
            raise ValueError(f"Existing stage marker does not match protocol: {marker}")
        print("A1_SCALED_REUSE", name, flush=True)
        return
    if gpu:
        wait_gpu(control, name)
    log_path = control / (name + ".log")
    if log_path.exists():
        raise FileExistsError(f"Preserve existing partial stage and log before restart: {log_path}")
    state(control, "running", name)
    with log_path.open("x", encoding="utf8", buffering=1) as log:
        result = subprocess.run([sys.executable, "-u", str(HERE / filename), *args], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; inspect {log_path}")
    if not marker.exists():
        raise RuntimeError(f"No completion marker from {name}")
    done = json.loads(marker.read_text(encoding="utf8"))
    if done.get("status") != "complete" or done.get("config_sha256") != sha(CONFIG):
        raise RuntimeError(f"Invalid completion marker from {name}")
    print("A1_SCALED_STAGE_COMPLETE", name, flush=True)


def main():
    cfg = config()
    out = ROOT / cfg["output_dir"]
    control = out / "run_control_v0_1"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another scaled A1 supervisor is active") from error
    stage = "dependency_lock"
    try:
        preflight = json.loads((out / "preflight.json").read_text(encoding="utf8"))
        if preflight.get("status") != "complete" or preflight.get("config_sha256") != sha(CONFIG):
            raise ValueError("CPU preflight is incomplete or mismatched")
        hashes = dependencies(cfg)
        model_lock = model_fingerprint(cfg)
        record = {"status": "complete", "sha256": hashes, "base_model_files": model_lock,
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
            "limitations": ["The model file fingerprint is checked using file size and mtime between stages.",
                            "GPU idleness checks are advisory against unrelated processes not using this queue."]}
        lock_file = control / "dependency_lock.json"
        if lock_file.exists() and json.loads(lock_file.read_text(encoding="utf8")) != record:
            raise ValueError("Prior dependency lock differs")
        if not lock_file.exists():
            lock_file.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        stage = "waiting_for_expanded_evaluation"
        while True:
            upstream = upstream_status(cfg)
            if upstream.get("status") == "complete":
                break
            state(control, "waiting", stage, {"upstream_status": upstream.get("status"), "upstream_stage": upstream.get("stage")})
            time.sleep(30)
        stage = "gpu_preflight"
        execute(control, cfg, stage, "gpu_preflight_scaled_v0_1.py", [], out / "gpu_preflight.json", hashes, model_lock)
        # Complete the primary SFT-versus-A1 comparison for every seed first.
        for seed in cfg["seeds"]:
            for method in ("F0", "A1"):
                stage = f"train_{seed}_{method}"
                execute(control, cfg, stage, "train_scaled_v0_1.py", ["--seed", str(seed), "--method", method],
                        out / "adapters" / str(seed) / method / "result.json", hashes, model_lock)
                for dataset in ("broad", "paired"):
                    stage = f"evaluate_{dataset}_{seed}_{method}"
                    execute(control, cfg, stage, "evaluate_scaled_v0_1.py", ["--seed", str(seed), "--method", method,
                        "--set", dataset], out / "evaluation" / dataset / str(seed) / method / "metrics.json", hashes, model_lock)
        for method in cfg["paired_baselines"]:
            stage = f"evaluate_paired_{method}"
            execute(control, cfg, stage, "evaluate_scaled_v0_1.py", ["--method", method, "--set", "paired"],
                    out / "evaluation/paired" / method / "metrics.json", hashes, model_lock)
        for seed in cfg["seeds"]:
            for method in ("F1", "F1T", "A1G"):
                stage = f"train_{seed}_{method}"
                execute(control, cfg, stage, "train_scaled_v0_1.py", ["--seed", str(seed), "--method", method],
                        out / "adapters" / str(seed) / method / "result.json", hashes, model_lock)
                for dataset in ("broad", "paired"):
                    stage = f"evaluate_{dataset}_{seed}_{method}"
                    execute(control, cfg, stage, "evaluate_scaled_v0_1.py", ["--seed", str(seed), "--method", method,
                        "--set", dataset], out / "evaluation" / dataset / str(seed) / method / "metrics.json", hashes, model_lock)
        stage = "summarize"
        execute(control, cfg, stage, "summarize_scaled_v0_1.py", [], out / "summary_candidate_validation_v0_1.json",
                hashes, model_lock, gpu=False)
        state(control, "complete", "all")
    except Exception as error:
        state(control, "failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
