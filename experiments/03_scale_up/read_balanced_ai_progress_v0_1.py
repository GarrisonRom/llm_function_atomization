#!/usr/bin/env python3
"""Inspect the synthetic AI-feedback supervisor without modifying artifacts."""
import json
from pathlib import Path

out = Path("outputs/experiments/balanced_synthetic_ai_feedback_v0_1")
control = out / "run_control_v0_1"
path = control / "state.json"
if not path.exists():
    print("BALANCED_AI_STATE missing", flush=True)
else:
    state = json.loads(path.read_text(encoding="utf8"))
    pid = state.get("pid")
    command = Path(f"/proc/{pid}/cmdline")
    print("BALANCED_AI_STATE", json.dumps(state, ensure_ascii=False), "PROCESS",
          command.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if command.exists() else None,
          flush=True)
    logs = sorted(control.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
    if logs:
        print("BALANCED_AI_LOG", json.dumps(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-6:],
                                            ensure_ascii=False), flush=True)
