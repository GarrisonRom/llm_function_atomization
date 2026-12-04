#!/usr/bin/env python3
import json
from pathlib import Path

control = Path("outputs/experiments/balanced_synthetic_nlft_v0_1/run_control_v0_1")
state = json.loads((control / "state.json").read_text(encoding="utf8"))
pid = state["pid"]
proc = Path(f"/proc/{pid}/cmdline")
print("BALANCED_STATE", json.dumps(state), "PROCESS",
      proc.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if proc.exists() else None, flush=True)
logs = sorted(control.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
if logs:
    print("BALANCED_LOG", "\n".join(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-4:]), flush=True)
