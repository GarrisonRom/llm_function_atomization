#!/usr/bin/env python3
"""Publish local research figures to the existing remote project, with hashes."""
import getpass
import hashlib
from pathlib import Path
import shlex

import paramiko

ROOT = Path(__file__).resolve().parents[2]
REMOTE_ROOT = "/root/autodl-tmp/llm_function_atomization"
SPHERE = "outputs/figures/spherical_span_structure_20261124_v1"
PLANE = "outputs/figures/gradient_plane_views_20261124_v1"
FILES = ([f"{SPHERE}/{x}" for x in ("spherical_span_3d_axes.png", "spherical_span_3d_axes.pdf",
          "spherical_span_3d_axes.svg", "plot_sphere_with_axes.py", "axes_figure_manifest.json")] +
         [f"{PLANE}/{x}" for x in ("pca_tsne_comparison.png", "pca_tsne_comparison.pdf", "pca_tsne_comparison.svg",
          "pca12.png", "pca13.png", "tsne30.png", "tsne50.png", "plot_plane_views.py", "plane_embeddings.npz",
          "manifest.json", "图形与补充实验说明.md")])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    password = getpass.getpass("SSH password (not stored): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect("connect.bjb2.seetacloud.com", port=17284, username="root", password=password,
                   look_for_keys=False, allow_agent=False, timeout=20)
    try:
        with client.open_sftp() as sftp:
            for relative in FILES:
                remote_relative = relative.replace("图形与补充实验说明.md", "图形与补充实验说明_20261124_v3.md")
                local, remote = ROOT / relative, REMOTE_ROOT + "/" + remote_relative
                expected = digest(local)
                try:
                    sftp.stat(remote)
                    exists = True
                except FileNotFoundError:
                    exists = False
                if not exists:
                    sftp.put(str(local), remote, confirm=True)
                _, stdout, stderr = client.exec_command("sha256sum -- " + shlex.quote(remote))
                output, error, rc = stdout.read().decode("utf-8"), stderr.read(), stdout.channel.recv_exit_status()
                if rc != 0 or error or output.split()[0] != expected:
                    raise ValueError("remote file differs or hash failed: " + relative)
                print("verified", relative, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
