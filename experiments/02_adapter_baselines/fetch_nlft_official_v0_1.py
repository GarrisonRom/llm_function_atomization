#!/usr/bin/env python3
"""Fetch a pinned, license-preserving snapshot of the official NLFT code."""
from __future__ import annotations

import base64
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "ef88576ac685c2ecd12f7471985340bc08180832"
REPO = "Julia-LiuJ/NLFT"
DEST = ROOT / "related_work/sources/nlft_official_ef88576a"
FILES = (
    "LICENSE", "README.md", "finetune-correct.sh", "prompter.py",
    "finetune_unlikelihood_dynamic_correct.py",
    "modeling_llama_unlikelihood_dynamic_correct.py", "templates/alpaca.json",
)


def fetch(path: str) -> tuple[bytes, str]:
    escaped = urllib.parse.quote(path, safe="/")
    url = f"https://api.github.com/repos/{REPO}/contents/{escaped}?ref={COMMIT}"
    request = urllib.request.Request(url, headers={"User-Agent": "functional-atomization-research"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    raw = base64.b64decode(data["content"])
    blob_hash = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob_hash != data["sha"]:
        raise ValueError(f"Git blob mismatch: {path}")
    return raw, blob_hash


def main() -> None:
    if DEST.exists():
        raise FileExistsError(DEST)
    fetched = {path: fetch(path) for path in FILES}
    DEST.mkdir(parents=True)
    manifest = {"repository": f"https://github.com/{REPO}", "commit": COMMIT,
                "license": "Apache-2.0", "files": {}}
    for path, (raw, git_blob) in fetched.items():
        dest = DEST / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        manifest["files"][path] = {"git_blob_sha1": git_blob, "sha256": hashlib.sha256(raw).hexdigest()}
    (DEST / "SOURCE.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print("PINNED_SOURCE", DEST, COMMIT)


if __name__ == "__main__":
    main()
