#!/usr/bin/env python3
"""Download compact supplement results with remote/local SHA256 comparison."""
import getpass
import hashlib
from pathlib import Path
import shlex

import paramiko

ROOT = Path(__file__).resolve().parents[2]
REMOTE_ROOT = "/root/autodl-tmp/llm_function_atomization"
BASE = "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
AUDIT = "outputs/data_audits/paper_existing_clues_review_packets_20261124_v1"
FILES = ([f"{BASE}/anonymous_structure_k_multiseed_20261124_v1/{x}" for x in
          ("input_manifest.json", "status.json", "comparisons_k04.json", "comparisons_k08.json", "comparisons_k16.json", "comparisons_k32.json")] +
         [f"{BASE}/anonymous_structure_holdouts_20261124_v1/{x}" for x in
          ("input_manifest.json", "status.json", "summary.json")] +
         [f"{BASE}/anonymous_sketch_sensitivity_20261124_v1/{x}" for x in
          ("input_manifest.json", "status.json", "summary.json")] +
         [f"{BASE}/generation_health_snapshot_20261124_v1/summary.json"] +
         [f"{AUDIT}/{x}" for x in ("manifest.json", "evidence.jsonl.gz", "direct_ai_text_pair_review.jsonl", "direct_ai_text_pair_review_summary.json")])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def main():
    secret = getpass.getpass("SSH password (not stored): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect("connect.bjb2.seetacloud.com", port=17284, username="root", password=secret,
                   look_for_keys=False, allow_agent=False, timeout=20)
    try:
        with client.open_sftp() as sftp:
            for relative in FILES:
                remote, local = REMOTE_ROOT + "/" + relative, ROOT / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                _, stdout, stderr = client.exec_command("sha256sum -- " + shlex.quote(remote))
                checksum = stdout.read().decode("ascii").split()[0]
                if stdout.channel.recv_exit_status() != 0 or stderr.read():
                    raise RuntimeError("remote hash command failed: " + relative)
                if local.exists():
                    if digest(local) != checksum:
                        raise FileExistsError("refusing to overwrite changed file " + str(local))
                else:
                    sftp.get(remote, str(local))
                if digest(local) != checksum:
                    raise ValueError("SHA256 mismatch: " + relative)
                print("verified", relative, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
