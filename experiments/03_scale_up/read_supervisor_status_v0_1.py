#!/usr/bin/env python3
"""Summarize each detached experiment supervisor and its latest log."""
import json
from pathlib import Path

root = Path("outputs/experiments/scale_four_operations_v0_1")
for name in ("run_control_v0_2", "mixed_run_control_v0_1", "postprocess_control_v0_1", "cross_sft_control_v0_1"):
    directory = root / name
    state = directory / "state.json"
    if state.exists():
        print("SUPERVISOR", name, json.dumps(json.loads(state.read_text(encoding="utf8"))), flush=True)
    logs = sorted(directory.glob("run_*.log"), key=lambda path: path.stat().st_mtime)
    if logs:
        with logs[-1].open(encoding="utf8", errors="replace") as handle:
            lines = handle.readlines()
        print("TAIL", name, "\n" + "".join(lines[-7:]), flush=True)
