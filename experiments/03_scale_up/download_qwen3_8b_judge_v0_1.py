#!/usr/bin/env python3
"""Download a pinned Qwen3-8B checkpoint and verify its LFS SHA-256 values."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
REPO = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd66066d109eabc6255188de91218"
ENDPOINT = "https://hf-mirror.com"
DEST = ROOT / "models/base/qwen3_8b_judge"
CONTROL = ROOT / "models/base/qwen3_8b_download_control_v0_1"
NEEDED = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
          "tokenizer_config.json", "vocab.json", "merges.txt", "README.md", "LICENSE")


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    temporary = CONTROL / f"state.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(temporary, CONTROL / "state.json")
    print("QWEN8B_DOWNLOAD_CONTROL", json.dumps(value, ensure_ascii=False), flush=True)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "download.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A Qwen3-8B download already holds the lock")
    stage = "metadata"
    try:
        marker = CONTROL / "manifest.json"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf8"))
            if saved["status"] != "complete" or saved["revision"] != REVISION:
                raise ValueError("Existing download manifest differs")
            state("complete", "verified_existing")
            return
        state("running", stage)
        metadata = HfApi(endpoint=ENDPOINT).model_info(REPO, revision=REVISION, files_metadata=True, timeout=30)
        if metadata.sha != REVISION or metadata.gated:
            raise ValueError("Unexpected source revision or gated model")
        card = metadata.card_data.to_dict() if metadata.card_data else {}
        if card.get("license") != "apache-2.0":
            raise ValueError("Unexpected checkpoint license metadata")
        listed = {item.rfilename: item for item in metadata.siblings}
        weights = sorted(name for name in listed if name.endswith(".safetensors"))
        if len(weights) != 5 or any(name not in listed for name in NEEDED):
            raise ValueError("The pinned checkpoint file list changed")
        filenames = list(NEEDED) + weights
        stage = "download"
        state("running", stage, {"weight_bytes": sum(listed[name].size for name in weights)})
        snapshot_download(repo_id=REPO, revision=REVISION, endpoint=ENDPOINT, local_dir=DEST,
                          allow_patterns=filenames, max_workers=2)
        stage = "verify"
        state("running", stage)
        files = {}
        for name in filenames:
            path = DEST / name
            expected = listed[name]
            if not path.is_file() or path.stat().st_size != expected.size:
                raise ValueError(f"Size mismatch for {name}")
            actual = sha(path)
            lfs = getattr(expected.lfs, "sha256", None)
            if lfs and actual != lfs:
                raise ValueError(f"LFS SHA-256 mismatch for {name}")
            files[name] = {"bytes": expected.size, "sha256": actual, "upstream_lfs_sha256": lfs}
            print("QWEN8B_FILE_VERIFIED", name, expected.size, actual, flush=True)
        result = {"status": "complete", "model_id": REPO, "revision": REVISION, "license": "apache-2.0",
                  "source_endpoint": ENDPOINT, "files": files,
                  "script_sha256": sha(Path(__file__)),
                  "note": "Weights were verified against LFS hashes reported by the pinned mirror metadata; non-LFS files have local hashes."}
        with marker.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
