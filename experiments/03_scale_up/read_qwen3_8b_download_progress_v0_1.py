#!/usr/bin/env python3
"""Read checkpoint download progress and process status."""
import json
from pathlib import Path

control = Path("models/base/qwen3_8b_download_control_v0_1")
path = control / "state.json"
if not path.exists():
    print("QWEN8B_STATE missing", flush=True)
else:
    value = json.loads(path.read_text(encoding="utf8"))
    proc = Path(f"/proc/{value.get('pid')}/cmdline")
    print("QWEN8B_STATE", json.dumps(value, ensure_ascii=False), "PROCESS",
          proc.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if proc.exists() else None,
          flush=True)
    files = Path("models/base/qwen3_8b_judge")
    if files.exists():
        print("QWEN8B_LOCAL_BYTES", sum(p.stat().st_size for p in files.rglob("*") if p.is_file()), flush=True)
    logs = sorted(control.glob("run_*.log"), key=lambda item: item.stat().st_mtime)
    if logs:
        print("QWEN8B_LOG", json.dumps(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-8:],
                                       ensure_ascii=False), flush=True)
