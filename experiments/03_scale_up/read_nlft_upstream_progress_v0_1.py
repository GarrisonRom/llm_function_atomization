#!/usr/bin/env python3
"""Inspect the author-style objective supervisor and its latest log."""
import json
from pathlib import Path

control = Path("outputs/experiments/nlft_upstream_objective_qwen_v0_1/run_control_v0_1")
path = control / "state.json"
if not path.exists():
    print("NLFT_UPSTREAM_STATE missing", flush=True)
else:
    value = json.loads(path.read_text(encoding="utf8"))
    proc = Path(f"/proc/{value.get('pid')}/cmdline")
    print("NLFT_UPSTREAM_STATE", json.dumps(value, ensure_ascii=False), "PROCESS",
          proc.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if proc.exists() else None,
          flush=True)
    logs = sorted(control.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
    if logs:
        print("NLFT_UPSTREAM_LOG", json.dumps(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-6:],
                                              ensure_ascii=False), flush=True)
