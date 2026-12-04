#!/usr/bin/env python3
"""Download saved plane-figure vectors, verifying server and source hashes."""
import getpass
import hashlib
import json
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "outputs/figures/gradient_plane_views_20261124_v1/extracted"
REMOTE = "/root/autodl-tmp/llm_function_atomization/outputs/figures/gradient_plane_views_20261124_v1/extracted"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    password = getpass.getpass("SSH password (not stored): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect("connect.bjb2.seetacloud.com", port=17284, username="root",
                   password=password, look_for_keys=False, allow_agent=False, timeout=20)
    DEST.mkdir(parents=True, exist_ok=False)
    try:
        with client.open_sftp() as sftp:
            for filename in ("manifest.json", "cluster_ids.npy", "vectors.npy"):
                sftp.get(REMOTE + "/" + filename, str(DEST / filename))
                print("downloaded", filename, flush=True)
        metadata = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
        for filename, key in (("vectors.npy", "vectors_sha256"), ("cluster_ids.npy", "cluster_ids_sha256")):
            if digest(DEST / filename) != metadata[key]:
                raise ValueError("SHA256 mismatch: " + filename)
        print("all downloaded inputs verified", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
