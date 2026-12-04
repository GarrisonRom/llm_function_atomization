#!/usr/bin/env python3
import subprocess

out = subprocess.run(["ps", "-eo", "pid,ppid,etime,pcpu,pmem,args"], capture_output=True, text=True, check=True)
for line in out.stdout.splitlines():
    if "llm_function_atomization/experiments/03_scale_up" in line:
        print("PROCESS", line.strip(), flush=True)
gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
                     capture_output=True, text=True, check=False)
print("GPU_PROCESSES", gpu.stdout.strip(), flush=True)
