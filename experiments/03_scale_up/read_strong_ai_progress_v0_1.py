#!/usr/bin/env python3
"""Inspect the 8B judge supervisor and its most recent log."""
import json
from pathlib import Path

control = Path("outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1")
path = control / "state.json"
if not path.exists():
    print("STRONG_AI_STATE missing", flush=True)
else:
    value = json.loads(path.read_text(encoding="utf8"))
    proc = Path(f"/proc/{value.get('pid')}/cmdline")
    print("STRONG_AI_STATE", json.dumps(value, ensure_ascii=False), "PROCESS",
          proc.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if proc.exists() else None,
          flush=True)
    logs = sorted(control.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
    if logs:
        print("STRONG_AI_LOG", json.dumps(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-6:],
                                          ensure_ascii=False), flush=True)
