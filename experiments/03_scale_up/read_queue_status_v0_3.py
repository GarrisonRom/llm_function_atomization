#!/usr/bin/env python3
"""Read the current queue and owning processes without modifying experiment files."""
import json
import os
from pathlib import Path
import subprocess

base = Path("outputs/experiments")
controls = [
    ("primary", base / "scale_four_operations_v0_1/run_control_v0_2"),
    ("larger", base / "scale_four_operations_v0_2/run_control_v0_2"),
    ("mixed", base / "scale_four_operations_v0_1/mixed_run_control_v0_1"),
    ("cross", base / "scale_four_operations_v0_1/cross_sft_control_v0_1"),
    ("prompt", base / "scale_four_operations_v0_1/prompt_parity_control_v0_1"),
    ("postprocess", base / "scale_four_operations_v0_1/postprocess_control_v0_1"),
    ("human_review", base / "scale_four_operations_v0_1/human_review_control_v0_1"),
]
for label, directory in controls:
    state = directory / "state.json"
    if not state.exists():
        print("CONTROL", label, "missing", flush=True)
        continue
    value = json.loads(state.read_text(encoding="utf8"))
    pid = value.get("pid")
    cmdline = Path(f"/proc/{pid}/cmdline")
    command = cmdline.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if cmdline.exists() else None
    print("CONTROL", label, json.dumps(value, ensure_ascii=False), "PROCESS", command, flush=True)
    logs = sorted(directory.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
    if logs:
        lines = logs[-1].read_text(encoding="utf8", errors="replace").splitlines()
        print("TAIL", label, json.dumps(lines[-3:], ensure_ascii=False), flush=True)

for args in (["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
             ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
             ["df", "-h", "/root/autodl-tmp"]):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    print("SYSTEM", " ".join(args), result.stdout.strip(), result.stderr.strip(), flush=True)
