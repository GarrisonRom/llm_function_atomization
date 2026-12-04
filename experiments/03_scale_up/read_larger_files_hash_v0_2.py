import hashlib
from pathlib import Path

for name in ("experiments/03_scale_up/run_larger_job_v0_2.py", "experiments/03_scale_up/larger_scale_protocol_v0_2.json"):
    print("REMOTE_SHA256", name, hashlib.sha256(Path(name).read_bytes()).hexdigest(), flush=True)
