#!/usr/bin/env python3
"""Wait for 20 completed arms, then generate exploratory paired answers only."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/training/paper_pipeline_intervention_generation_ari06_20261124.json"
WORKER = ROOT / "experiments/11_paper_pipeline/generate_intervention_comparisons.py"
QUEUE_DIR = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/control"
STATUS = QUEUE_DIR / "generation_ari06_20261124_v1_status.json"
LOG = QUEUE_DIR / "generation_ari06_20261124_v1_worker.log"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


def main():
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    if STATUS.exists() or LOG.exists():
        raise FileExistsError("queue already exists; refusing to overwrite")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg["gpu_max_memory_fraction"] > 0.30 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource limit invalid")
    intervention = ROOT / cfg["intervention_directory"]
    expected = {op + "/" + mode for op in cfg["operations"] for mode in cfg["modes"]}
    immutable = {"config_sha256": digest(CONFIG), "worker_sha256": digest(WORKER),
                 "queue_script_sha256": digest(Path(__file__))}
    start = time.monotonic()
    try:
        while True:
            p = intervention / "status.json"
            state = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            status = state.get("status", "not_yet_created")
            atomic(STATUS, {"status": "waiting_for_training", "training_status": status,
                "completed_arm_count": len(state.get("completed_arms", [])),
                "elapsed_seconds": round(time.monotonic() - start, 1), **immutable,
                "updated_utc": datetime.now(timezone.utc).isoformat()})
            if status in ("failed", "failed_or_interrupted", "aborted"):
                raise RuntimeError("intervention training did not complete")
            if status == "complete":
                manifest = json.loads((intervention / "manifest.json").read_text(encoding="utf-8"))
                if manifest.get("status") != "complete" or set(manifest["completed_arms"]) != expected:
                    raise ValueError("training does not contain exactly the expected 20 arms")
                break
            time.sleep(20)
        if digest(CONFIG) != immutable["config_sha256"] or digest(WORKER) != immutable["worker_sha256"]:
            raise ValueError("frozen config or worker changed while waiting")
        if shutil.disk_usage(ROOT).free < cfg["disk_min_remaining_gib"] * 1024**3:
            raise RuntimeError("disk reserve below configured limit")
        while True:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
            free_mib = float(result.stdout.strip().splitlines()[0])
            if free_mib >= cfg["gpu_min_free_gib"] * 1024:
                break
            atomic(STATUS, {"status": "waiting_for_gpu_memory", "free_mib": free_mib,
                "required_mib": cfg["gpu_min_free_gib"] * 1024, **immutable,
                "updated_utc": datetime.now(timezone.utc).isoformat()})
            time.sleep(20)
        if digest(CONFIG) != immutable["config_sha256"] or digest(WORKER) != immutable["worker_sha256"]:
            raise ValueError("frozen config or worker changed while waiting for GPU")
        env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
               "TOKENIZERS_PARALLELISM": "false"}
        with LOG.open("xb", buffering=0) as log:
            child = subprocess.Popen([sys.executable, "-u", str(WORKER), "--config",
                str(CONFIG.relative_to(ROOT))], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT)
            atomic(STATUS, {"status": "generating_answers_only", "worker_pid": child.pid,
                "training_manifest_sha256": digest(intervention / "manifest.json"), **immutable,
                "updated_utc": datetime.now(timezone.utc).isoformat()})
            code = child.wait()
        if code:
            raise RuntimeError("generation worker failed with exit code " + str(code))
        output = ROOT / cfg["output_directory"]
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if result.get("status") != "complete":
            raise ValueError("worker exited without a complete result")
        atomic(STATUS, {"status": "generation_complete_not_scored", "result_sha256": digest(output / "result.json"),
            "elapsed_seconds": round(time.monotonic() - start, 1), **immutable,
            "updated_utc": datetime.now(timezone.utc).isoformat()})
    except BaseException as exc:
        atomic(STATUS, {"status": "failed_or_interrupted", "error": str(exc),
            "traceback": traceback.format_exc(), "elapsed_seconds": round(time.monotonic() - start, 1),
            **immutable, "updated_utc": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    main()
