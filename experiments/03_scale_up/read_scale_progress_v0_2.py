#!/usr/bin/env python3
"""Print a compact read-only snapshot of a detached scale run."""
import pathlib
import subprocess

root = pathlib.Path("outputs/experiments/scale_four_operations_v0_1")
control = root / "run_control_v0_2"
state = control / "state.json"
if state.exists():
    print("STATE", state.read_text(encoding="utf8").strip(), flush=True)
for log in sorted(control.glob("run_*.log"), key=lambda path: path.stat().st_mtime)[-1:]:
    with log.open(encoding="utf8", errors="replace") as handle:
        lines = handle.readlines()
    print("LOG", log, "\n" + "".join(lines[-30:]), flush=True)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                     capture_output=True, text=True, check=False)
print("GPU", gpu.stdout.strip(), flush=True)
for op in ("produce", "judge", "choose", "change"):
    models = [p.parent.name for p in (root / "adapters" / op).glob("*/result.json")]
    evaluations = [p.parent.name for p in (root / "evaluation" / op).glob("*/metrics.json")]
    print("DONE", op, "models", ",".join(sorted(models)), "validation", ",".join(sorted(evaluations)), flush=True)
