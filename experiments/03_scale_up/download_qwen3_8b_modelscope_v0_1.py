#!/usr/bin/env python3
"""Resume the pinned Qwen3-8B checkpoint through the ModelScope file API."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from huggingface_hub import HfApi
import requests

import download_qwen3_8b_judge_v0_1 as common

ROOT = Path(__file__).resolve().parents[2]
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
URL = "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-8B/repo"
PARTS = common.DEST / ".modelscope-incomplete"


def git_blob(path):
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path, info):
    if not path.is_file() or path.stat().st_size != info.size:
        return None
    actual = common.sha(path)
    expected_lfs = getattr(info.lfs, "sha256", None)
    if expected_lfs:
        if actual != expected_lfs:
            return None
    elif not info.blob_id or git_blob(path) != info.blob_id:
        return None
    return {"bytes": info.size, "sha256": actual, "upstream_lfs_sha256": expected_lfs,
            "upstream_git_blob_sha1": info.blob_id}


def download_one(name, info):
    destination = common.DEST / name
    verified = inspect(destination, info)
    if verified:
        print("MODELSCOPE_FILE_REUSE", name, info.size, flush=True)
        return name, verified
    if destination.exists():
        raise ValueError(f"Existing completed file does not match pinned metadata; retained: {destination}")
    PARTS.mkdir(parents=True, exist_ok=True)
    partial = PARTS / (name + ".partial")
    params = {"Revision": "master", "FilePath": name}
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > info.size:
            raise ValueError(f"Partial file exceeds expected size; retained: {partial}")
        if offset == info.size:
            break
        try:
            headers = {"Range": f"bytes={offset}-"}
            with requests.get(URL, params=params, headers=headers, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                expected_prefix = f"bytes {offset}-"
                valid_range = response.status_code == 206 and response.headers.get("Content-Range", "").startswith(expected_prefix)
                full_response = response.status_code == 200 and offset == 0
                if not valid_range and not full_response:
                    raise ValueError(f"Server returned an unexpected range for {name}: {response.status_code}")
                with partial.open("ab") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if partial.stat().st_size != info.size:
                raise IOError(f"Incomplete transfer: {name}")
            break
        except (requests.RequestException, OSError) as error:
            print("MODELSCOPE_DOWNLOAD_RETRY", name, attempt + 1, type(error).__name__, str(error)[:200], flush=True)
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 30))
    verified = inspect(partial, info)
    if not verified:
        raise ValueError(f"Pinned source hash mismatch; partial retained: {name}")
    os.replace(partial, destination)
    print("MODELSCOPE_FILE_VERIFIED", name, info.size, verified["sha256"], flush=True)
    return name, verified


def main():
    common.CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (common.CONTROL / "download.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another Qwen3-8B download holds the lock")
    stage = "metadata"
    try:
        marker = common.CONTROL / "manifest.json"
        if marker.exists():
            value = json.loads(marker.read_text(encoding="utf8"))
            if value.get("status") != "complete" or value.get("revision") != REVISION:
                raise ValueError("Existing manifest differs")
            common.state("complete", "verified_existing")
            return
        common.state("running", stage)
        metadata = HfApi(endpoint=common.ENDPOINT).model_info(common.REPO, revision=REVISION,
                                                              files_metadata=True, timeout=30)
        if metadata.sha != REVISION or metadata.gated or metadata.card_data.to_dict().get("license") != "apache-2.0":
            raise ValueError("Unexpected metadata revision, gated status or license")
        listed = {item.rfilename: item for item in metadata.siblings}
        weights = sorted(name for name in listed if name.endswith(".safetensors"))
        names = list(common.NEEDED) + weights
        if len(weights) != 5 or any(name not in listed for name in names):
            raise ValueError("Pinned file list is incomplete")
        common.DEST.mkdir(parents=True, exist_ok=True)
        stage = "download"
        common.state("running", stage, {"mirror": "modelscope", "weight_bytes": sum(listed[x].size for x in weights)})
        files = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(download_one, name, listed[name]): name for name in names}
            for future in as_completed(jobs):
                name, result = future.result()
                files[name] = result
        result = {"status": "complete", "model_id": common.REPO, "revision": REVISION, "license": "apache-2.0",
                  "source_endpoint": URL, "source_branch": "master", "verified_against": common.ENDPOINT,
                  "files": dict(sorted(files.items())), "script_sha256": common.sha(Path(__file__)),
                  "note": "Weights were verified against the pinned LFS SHA-256 metadata; other files were verified against pinned git blob hashes."}
        with marker.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        common.state("complete", "all")
    except Exception as error:
        common.state("failed", stage, str(error))
        traceback.print_exc()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
