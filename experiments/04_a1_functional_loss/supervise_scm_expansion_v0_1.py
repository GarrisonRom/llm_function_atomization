#!/usr/bin/env python3
"""Run the additional source groups and combine after the parent run completes."""
from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_scm_expansion_v0_1.json"


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    parent = json.loads((ROOT / cfg["parent_local_config"]).read_text(encoding="utf8"))
    precision = json.loads((ROOT / cfg["parent_precision_config"]).read_text(encoding="utf8"))
    out = ROOT / cfg["output_dir"]
    control = out / "run_control"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another expansion supervisor is active") from error
    state_path = control / "state.json"
    names = ["run_scm_expansion_v0_1.py", "prepare_scm_expansion_v0_1.py", "aggregate_scm_expansion_v0_1.py",
             "summarize_scm_expansion_v0_1.py", "summarize_scm_local_v0_1.py", "scm_local_core_v0_1.py",
             "run_scm_local_v0_1.py", "prepare_scm_local_v0_1.py", "scaled_common_v0_1.py", "train_v0_1.py",
             "evaluate_v0_1.py", "build_data_v0_1.py", "supervise_scm_expansion_v0_1.py"]
    files = [CONFIG, ROOT / cfg["parent_local_config"], ROOT / cfg["parent_precision_config"],
             ROOT / cfg["parent_selection"], out / "selection.json", *(HERE / name for name in names)]
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in files}
    freeze_path = control / "dependency_lock.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf8")) != frozen:
        raise ValueError("Existing expansion dependency lock differs")
    if not freeze_path.exists():
        with freeze_path.open("x", encoding="utf8") as stream:
            json.dump(frozen, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

    def state(status, stage, detail=None):
        obj = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
               "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        pending = state_path.with_suffix(".pending")
        pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        os.replace(pending, state_path)
        print("A1_SCM_EXPANSION_STATE", json.dumps(obj, ensure_ascii=False), flush=True)

    def check_frozen():
        for name, digest in frozen.items():
            if sha(ROOT / name) != digest:
                raise ValueError("Frozen expansion dependency changed: " + name)

    def run(stage, command, marker):
        check_frozen()
        if marker.exists():
            obj = json.loads(marker.read_text(encoding="utf8"))
            if obj.get("status") != "complete" or obj.get("config_sha256") != sha(CONFIG):
                raise ValueError("Existing stage marker is mismatched: " + str(marker))
            print("A1_SCM_EXPANSION_REUSE", stage, flush=True)
            return
        state("running", stage)
        process = subprocess.run([sys.executable, "-u", *[str(part) for part in command]], cwd=ROOT, check=False)
        if process.returncode:
            raise RuntimeError(f"{stage} exited with code {process.returncode}")
        if not marker.exists():
            raise RuntimeError(f"{stage} has no completion marker")
        obj = json.loads(marker.read_text(encoding="utf8"))
        if obj.get("status") != "complete" or obj.get("config_sha256") != sha(CONFIG):
            raise ValueError("Produced stage marker is mismatched: " + str(marker))

    try:
        runner = HERE / "run_scm_expansion_v0_1.py"
        run("micro", [runner, "--mode", "micro", "--resume"], out / "micro/result.json")
        micro_result = json.loads((out / "micro/result.json").read_text(encoding="utf8"))
        with (out / "micro/interventions.jsonl").open(encoding="utf8") as stream:
            micro_rows = [json.loads(line) for line in stream]
        if (len(micro_rows) != len(parent["operations"]) or micro_result["pairs"] != len(micro_rows)
                or micro_result["intervention_records_sha256"] != sha(out / "micro/interventions.jsonl")):
            raise ValueError("Expansion micro output is incomplete or changed")
        upper = parent["learning_rate"] * parent["max_grad_norm"] + 1e-7
        for row in micro_rows:
            if set(row["branches"]) != set(precision["branches"]):
                raise ValueError("Expansion micro branch mismatch")
            for branch in row["branches"].values():
                if branch["status"] == "complete":
                    delta = branch["update"]["actual_parameter_delta_norm"]
                    if not math.isfinite(delta) or not 0 <= delta <= upper:
                        raise ValueError("Expansion micro parameter update is invalid")
            baseline = row["branches"]["F0"]["update"]["actual_parameter_delta_norm"]
            for name in ("F1N", "A1TN"):
                branch = row["branches"][name]
                if branch["status"] == "complete":
                    actual = branch["update"]["actual_parameter_delta_norm"]
                    if abs(actual-baseline) > 1e-7 + 0.02 * max(actual, baseline):
                        raise ValueError("Expansion micro norm match is outside tolerance")
        run("additional", [runner, "--mode", "additional", "--resume"], out / "additional/result.json")

        parent_state_path = ROOT / precision["output_dir"] / "run_control/state.json"
        while not (ROOT / cfg["parent_result"]).exists():
            check_frozen()
            parent_state = json.loads(parent_state_path.read_text(encoding="utf8"))
            if parent_state.get("status") not in ("running", "waiting"):
                raise RuntimeError("Parent SCM run did not finish successfully: " + json.dumps(parent_state))
            try:
                cmdline = Path(f"/proc/{parent_state['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf8", "replace")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                cmdline = ""
            if "supervise_scm_local_v0_2.py" not in cmdline:
                raise RuntimeError("Parent supervisor is absent while its state is nonterminal")
            state("waiting", "parent_main", {"parent_stage": parent_state.get("stage")})
            time.sleep(30)
        run("aggregate", [HERE / "aggregate_scm_expansion_v0_1.py"], out / "combined/result.json")
        run("summarize", [HERE / "summarize_scm_expansion_v0_1.py"], out / "combined/summary.json")
        state("complete", "all")
    except Exception as exc:
        state("failed", "supervisor", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
