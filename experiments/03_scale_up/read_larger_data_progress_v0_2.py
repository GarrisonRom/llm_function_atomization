#!/usr/bin/env python3
import pathlib
import subprocess

root = pathlib.Path("outputs/experiments/scale_four_operations_v0_2")
logs = sorted((root / "data_build_control").glob("*.log"), key=lambda p: p.stat().st_mtime)
if logs:
    with logs[-1].open(encoding="utf8", errors="replace") as handle:
        lines = handle.readlines()
    print("LARGER_DATA_LOG", logs[-1], "\n" + "".join(lines[-15:]), flush=True)
print("LARGER_DATA_MANIFEST", (root / "data/manifest.json").exists(), flush=True)
process = subprocess.run(["ps", "-eo", "pid,etime,pcpu,pmem,args"], capture_output=True, text=True, check=False)
print("LARGER_DATA_PROCESS", "\n".join(x for x in process.stdout.splitlines() if "build_larger_data_v0_2.py" in x), flush=True)
