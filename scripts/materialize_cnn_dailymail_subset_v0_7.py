#!/usr/bin/env python3
"""Record a verified subset of completed CNN/DailyMail 1.0 download files.

The full download can be retried independently. This never marks the full
three-shard training split as complete and does not alter the original files.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/cnn_dailymail_1_0"
DEST = ROOT / "data/raw/cnn_dailymail_1_0_subset_v0_7"
REVISION = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"
FILES = ("1.0.0/train-00000-of-00003.parquet", "1.0.0/validation-00000-of-00001.parquet",
         "1.0.0/test-00000-of-00001.parquet", "README.md")


def digest(path, algorithm):
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        if algorithm == "sha1":
            result.update(f"blob {path.stat().st_size}\0".encode())
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST}")
    origin = json.loads((SOURCE / "SOURCE.json").read_text(encoding="utf-8"))
    if origin.get("repo") != "abisee/cnn_dailymail" or origin.get("revision") != REVISION:
        raise ValueError("Unexpected original source or revision")
    checked = []
    for rel in FILES:
        path = SOURCE / rel
        metadata = SOURCE / ".cache/huggingface/download" / (rel + ".metadata")
        parts = metadata.read_text(encoding="utf-8").splitlines()
        if len(parts) < 2 or parts[0] != REVISION:
            raise ValueError(f"Missing or wrong revision in download metadata: {rel}")
        etag = parts[1].strip('"')
        algorithm = "sha256" if len(etag) == 64 else "sha1" if len(etag) == 40 else None
        if algorithm is None or digest(path, algorithm) != etag:
            raise ValueError(f"Downloaded file does not match its pinned LFS/Git digest: {rel}")
        checked.append({"path": rel, "bytes": path.stat().st_size, "sha256": digest(path, "sha256"),
                        "download_metadata_digest": etag, "download_metadata_digest_type": algorithm})
    stage = Path(tempfile.mkdtemp(prefix=".cnn-subset-v0.7-staging-", dir=DEST.parent))
    try:
        for item in checked:
            target = stage / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(SOURCE / item["path"], target)
        manifest = {"status": "complete", "scope": "explicit_verified_subset_not_full_training_split",
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "repo": origin["repo"], "revision": REVISION, "source_url": origin["source_url"],
                    "download_endpoint": origin.get("download_endpoint"), "license": origin["license"],
                    "license_note": origin.get("license_note", ""), "files": checked,
                    "selection": list(FILES), "total_bytes": sum(x["bytes"] for x in checked),
                    "original_download_status": origin.get("status"),
                    "omitted_training_files": ["1.0.0/train-00001-of-00003.parquet", "1.0.0/train-00002-of-00003.parquet"],
                    "notes": ["Only the listed files are complete; other source shards remain outside this subset.",
                              "Files are hard links to the completed source files and are checked again before use."]}
        (stage / "SOURCE.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, DEST)
    except BaseException:
        print("STAGING_RETAINED", stage, flush=True)
        raise
    print("VERIFIED_SUBSET", DEST, "FILES", len(checked), "BYTES", manifest["total_bytes"], flush=True)


if __name__ == "__main__":
    main()
