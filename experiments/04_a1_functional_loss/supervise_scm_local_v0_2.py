#!/usr/bin/env python3
"""Run the FP32 feasibility stage, then the frozen exploratory main stage."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_scm_local_intervention_v0_2.json"
RUNNER = ROOT / "experiments/04_a1_functional_loss/run_scm_local_v0_2.py"
SUMMARY = ROOT / "experiments/04_a1_functional_loss/summarize_scm_local_v0_2.py"
HELPER = ROOT / "experiments/04_a1_functional_loss/summarize_scm_local_v0_1.py"


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    parent = json.loads((ROOT / cfg["parent_config"]).read_text(encoding="utf8"))
    output = ROOT / cfg["output_dir"]
    control = output / "run_control"
    control.mkdir(parents=True, exist_ok=True)
    state_path = control / "state.json"
    dependencies = [ROOT / "experiments/04_a1_functional_loss" / name for name in
                    ("run_scm_local_v0_1.py", "scm_local_core_v0_1.py", "train_v0_1.py",
                     "prepare_scm_local_v0_1.py", "scaled_common_v0_1.py", "evaluate_v0_1.py", "build_data_v0_1.py")]
    frozen = {str(p.relative_to(ROOT)): sha(p)
              for p in (CONFIG, RUNNER, SUMMARY, HELPER, ROOT / cfg["selection_path"], *dependencies)}

    def state(status, stage, detail=None):
        obj = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
               "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "frozen_sha256": frozen}
        pending = state_path.with_suffix(".pending")
        pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        os.replace(pending, state_path)
        print("A1_SCM_V2_STATE", json.dumps({k: obj[k] for k in ("status", "stage", "detail")}), flush=True)

    def check_frozen():
        for name, expected in frozen.items():
            if sha(ROOT / name) != expected:
                raise ValueError("Frozen file changed: " + name)

    def run(stage, program, mode):
        check_frozen()
        state("running", stage)
        result = subprocess.run([sys.executable, "-u", str(program), "--mode", mode], cwd=ROOT, check=False)
        if result.returncode:
            raise RuntimeError(f"{stage} exited with code {result.returncode}")

    try:
        run("micro", RUNNER, "micro")
        result = json.loads((output / "micro/result.json").read_text(encoding="utf8"))
        lines = (output / "micro/interventions.jsonl").read_text(encoding="utf8").splitlines()
        rows = [json.loads(line) for line in lines]
        if (result["status"] != "complete" or len(rows) != len(parent["operations"]) * parent["micro_pairs_per_operation"]
                or result["intervention_records_sha256"] != sha(output / "micro/interventions.jsonl")):
            raise ValueError("Micro run is incomplete or changed")
        upper = parent["learning_rate"] * parent["max_grad_norm"] + 1e-7
        for row in rows:
            for branch in row["branches"].values():
                if branch["status"] == "complete":
                    delta = branch["update"]["actual_parameter_delta_norm"]
                    if not math.isfinite(delta) or not 0 <= delta <= upper:
                        raise ValueError("Micro parameter update is non-finite or exceeds the clipping allowance")
            f0 = row["branches"]["F0"]["update"]["actual_parameter_delta_norm"]
            for name in ("F1N", "A1TN"):
                branch = row["branches"][name]
                if branch["status"] == "complete":
                    actual = branch["update"]["actual_parameter_delta_norm"]
                    if abs(actual - f0) > 1e-7 + 0.02 * max(actual, f0):
                        raise ValueError("Micro norm-matched update differs from F0 beyond rounding allowance")
        run("summarize_micro", SUMMARY, "micro")
        run("main", RUNNER, "main")
        run("summarize_main", SUMMARY, "main")
        state("complete", "all")
    except Exception as exc:
        state("failed", "supervisor", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
