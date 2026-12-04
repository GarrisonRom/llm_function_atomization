"""Print the experiment README hash and contents for synchronization review."""
import hashlib
from pathlib import Path

path = Path("experiments/03_scale_up/README.md")
data = path.read_bytes()
print("README_SHA256", hashlib.sha256(data).hexdigest(), flush=True)
print(data.decode("utf8"), flush=True)
