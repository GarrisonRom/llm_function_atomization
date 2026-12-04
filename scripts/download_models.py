"""Download pinned public starting models without starting training."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, snapshot_download
import requests


ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "models" / "base_models.json"
DESTINATION = ROOT / "models" / "base"
PATTERNS = ["LICENSE", "README.md", "*.json", "*.txt", "*.model", "*.safetensors"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_weights(model: dict, target: Path) -> None:
    """Use ModelScope for weights, verifying them against the pinned HF LFS hashes."""
    repo = model["repo"]
    hf_tree_url = f"{os.environ['HF_ENDPOINT']}/api/models/{repo}/tree/{model['revision']}"
    response = requests.get(hf_tree_url, params={"recursive": "true", "expand": "true"}, timeout=30)
    response.raise_for_status()
    weights = [item for item in response.json() if item.get("path", "").endswith(".safetensors")]
    response = requests.get(
        f"https://modelscope.cn/api/v1/models/{repo}/repo/files",
        params={"Revision": "master", "Recursive": "true"}, timeout=30,
    )
    response.raise_for_status()
    mirror_files = {item["Path"]: item for item in response.json()["Data"]["Files"]}
    if not weights:
        raise RuntimeError("No weight metadata found for the pinned revision")
    for item in weights:
        name = item["path"]
        expected_hash = (item.get("lfs") or {}).get("oid")
        size = item["size"]
        mirror = mirror_files.get(name, {})
        if not expected_hash or mirror.get("Sha256") != expected_hash or mirror.get("Size") != size:
            raise RuntimeError(f"Mirror and pinned upstream weight differ: {name}")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if digest_file(destination) != expected_hash:
                raise RuntimeError(f"Existing weight has a different checksum: {name}")
            continue
        chunk_size = 16 * 1024 * 1024
        spans = [(start, min(start + chunk_size, size) - 1) for start in range(0, size, chunk_size)]
        temporary = destination.with_name(destination.name + ".part")
        progress_path = temporary.with_name(temporary.name + ".ranges.json")
        identity = {
            "repo": repo, "revision": model["revision"], "file": name,
            "size": size, "sha256": expected_hash, "chunk_size": chunk_size,
        }
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (any(progress.get(key) != value for key, value in identity.items())
                    or not temporary.is_file() or temporary.stat().st_size != size):
                raise RuntimeError(f"Existing partial download has inconsistent metadata: {name}")
            saved = progress.get("completed_ranges", [])
            if (not isinstance(saved, list)
                    or any(type(index) is not int or not 0 <= index < len(spans) for index in saved)):
                raise RuntimeError(f"Existing partial download has invalid ranges: {name}")
            completed_ranges = set(saved)
        else:
            if temporary.exists():
                if not temporary.is_file() or temporary.stat().st_size != size:
                    raise RuntimeError(f"Existing partial download has an unexpected size: {name}")
            else:
                with temporary.open("xb") as stream:
                    stream.truncate(size)
            # An older partial download without range metadata cannot be trusted.
            completed_ranges = set()
            progress = {**identity, "completed_ranges": []}
            write_json(progress_path, progress)
        url = f"https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={quote(name)}"

        def fetch(span: tuple[int, int]) -> None:
            start, end = span
            for attempt in range(8):
                try:
                    with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                      stream=True, timeout=(20, 120)) as result:
                        result.raise_for_status()
                        expected_range = f"bytes {start}-{end}/{size}"
                        if result.status_code != 206 or result.headers.get("Content-Range") != expected_range:
                            raise RuntimeError("Server returned an unexpected byte range")
                        received = 0
                        with temporary.open("r+b") as stream:
                            stream.seek(start)
                            for block in result.iter_content(chunk_size=1024 * 1024):
                                if block:
                                    stream.write(block)
                                    received += len(block)
                        if received != end - start + 1:
                            raise RuntimeError("Incomplete byte range")
                    return
                except Exception:
                    if attempt == 7:
                        raise
                    time.sleep(min(2 ** attempt, 20))

        print(f"  {name}: resuming {len(completed_ranges)}/{len(spans)} ranges", flush=True)
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {
                executor.submit(fetch, span): index
                for index, span in enumerate(spans) if index not in completed_ranges
            }
            for future in as_completed(futures):
                future.result()
                completed_ranges.add(futures[future])
                progress["completed_ranges"] = sorted(completed_ranges)
                write_json(progress_path, progress)
                if len(completed_ranges) % 10 == 0 or len(completed_ranges) == len(spans):
                    print(f"  {name}: {len(completed_ranges)}/{len(spans)} ranges received", flush=True)
        if digest_file(temporary) != expected_hash:
            progress["completed_ranges"] = []
            write_json(progress_path, progress)
            raise RuntimeError(f"Downloaded weight checksum differs from pinned upstream: {name}")
        temporary.replace(destination)
        progress_path.unlink()


def download_one(api: HfApi, model: dict) -> dict:
    identifier = model["id"]
    if not identifier.replace("_", "").isalnum():
        raise ValueError("Invalid model identifier")
    target = DESTINATION / identifier
    marker = target / "SOURCE.json"
    if target.exists() and any(target.iterdir()):
        if not marker.is_file():
            raise RuntimeError("Destination already contains files without a SOURCE.json marker")
        existing = json.loads(marker.read_text(encoding="utf-8"))
        if (existing.get("repo"), existing.get("revision")) != (model["repo"], model["revision"]):
            raise RuntimeError("Destination belongs to a different model or revision")
    target.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "downloading",
        "started_utc": now(),
        "repo": model["repo"],
        "revision": model["revision"],
        "source_url": "https://huggingface.co/" + model["repo"],
        "download_endpoint": os.environ["HF_ENDPOINT"] + " (metadata); https://modelscope.cn (weights)",
        "license": model["license"],
        "stage": model["stage"],
    }
    write_json(marker, manifest)
    names = api.list_repo_files(repo_id=model["repo"], repo_type="model", revision=model["revision"])
    expected = sorted(name for name in names if any(fnmatch.fnmatchcase(name, p) for p in PATTERNS))
    if not any(name.endswith(".safetensors") for name in expected):
        raise RuntimeError("No model weight files found in the pinned revision")
    if shutil.disk_usage(DESTINATION).free < 20 * 1024**3:
        raise RuntimeError("Less than 20 GiB free in the target filesystem")
    snapshot_download(
        repo_id=model["repo"], repo_type="model", revision=model["revision"],
        allow_patterns=PATTERNS, ignore_patterns=["*.safetensors"], local_dir=str(target), max_workers=4,
    )
    download_weights(model, target)
    missing = [name for name in expected if not (target / name).is_file()]
    if missing:
        raise RuntimeError(f"Snapshot is incomplete: {len(missing)} expected files missing")
    files = [
        {"path": name, "bytes": (target / name).stat().st_size, "sha256": digest_file(target / name)}
        for name in expected
    ]
    manifest.update(
        status="complete", completed_utc=now(), files=files,
        total_bytes=sum(item["bytes"] for item in files),
    )
    write_json(marker, manifest)
    return {"id": identifier, "status": "complete", "files": len(files), "bytes": manifest["total_bytes"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Model IDs from base_models.json; default: all")
    args = parser.parse_args()
    models = json.loads(CATALOG.read_text(encoding="utf-8"))["models"]
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {item["id"] for item in models}
        if unknown:
            parser.error("Unknown model IDs: " + ", ".join(sorted(unknown)))
        models = [item for item in models if item["id"] in wanted]
    DESTINATION.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    results = []
    for index, model in enumerate(models, 1):
        print(f"[{index}/{len(models)}] {model['id']}: starting", flush=True)
        try:
            result = download_one(api, model)
        except Exception as exc:
            message = str(exc).split("?")[0].replace("\n", " ")[:300]
            result = {"id": model["id"], "status": "failed", "error": type(exc).__name__ + ": " + message}
        results.append(result)
        write_json(DESTINATION / "_download_summary.json", {"updated_utc": now(), "models": results})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if all(item["status"] == "complete" for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
