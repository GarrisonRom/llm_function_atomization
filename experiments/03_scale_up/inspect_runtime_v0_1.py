#!/usr/bin/env python3
"""Read-only progress snapshot for the scaled experiment."""
import datetime
import pathlib
import subprocess

root = pathlib.Path("outputs/experiments/scale_four_operations_v0_1")
print("TIME", datetime.datetime.now(datetime.timezone.utc).isoformat(), flush=True)
for name in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"):
    path = pathlib.Path(name)
    if path.exists():
        print("CGROUP", name, path.read_text().strip(), flush=True)
kernel = subprocess.run(["dmesg", "--ctime"], capture_output=True, text=True, check=False)
print("KERNEL", "\n".join(kernel.stdout.splitlines()[-20:]), kernel.stderr.strip(), flush=True)
for command in (["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                ["ps", "-eo", "pid,ppid,stat,etime,pcpu,pmem,args"]):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    lines = result.stdout.splitlines()
    if command[0] == "ps":
        lines = [line for line in lines if "python" in line.lower() or "ssh" in line.lower()]
    print("PROCESS", "\n".join(lines)[-9000:], flush=True)
for path in sorted(root.glob("adapters/*/*/result.json")):
    print("COMPLETED", path, flush=True)
for path in sorted(root.glob("adapters/*/*/train_log.jsonl")):
    result = path.with_name("result.json")
    if not result.exists():
        with path.open(encoding="utf8") as f:
            last = list(f)[-1:]
        print("INCOMPLETE", path, "".join(last), flush=True)
