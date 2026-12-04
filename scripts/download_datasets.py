"""Download the pinned, public research datasets listed in configs/data/sources.json."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# The endpoint is configurable; this mirror is useful on the current server.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, snapshot_download


ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "data" / "sources.json"
RAW = ROOT / "data" / "raw"
SLOWER_DATASETS = {
    "ceval", "ultrachat_200k", "ultrafeedback", "wikitext",
    "numinamath_cot", "wikipedia_zh_20231101", "tydiqa_primary",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(api: HfApi, source: dict) -> dict:
    name = source["id"]
    if not name.replace("_", "").isalnum():
        raise ValueError(f"Invalid local dataset ID: {name}")
    target = RAW / name
    marker = target / "SOURCE.json"

    if target.exists() and any(target.iterdir()):
        if not marker.is_file():
            raise RuntimeError("Destination already contains files without a SOURCE.json marker")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if (previous.get("repo"), previous.get("revision")) != (source["repo"], source["revision"]):
            raise RuntimeError("Destination belongs to a different dataset or revision")
    target.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "downloading",
        "started_utc": utc_now(),
        "repo": source["repo"],
        "revision": source["revision"],
        "source_url": "https://huggingface.co/datasets/" + source["repo"],
        "download_endpoint": os.environ["HF_ENDPOINT"],
        "license": source["license"],
        "license_note": source["note"],
        "selection": source["patterns"],
    }
    write_json(marker, manifest)

    remote_files = api.list_repo_files(
        repo_id=source["repo"], repo_type="dataset", revision=source["revision"]
    )
    expected = sorted(
        name for name in remote_files
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in source["patterns"])
    )
    if not expected:
        raise RuntimeError("No repository files match the requested selection")
    if shutil.disk_usage(RAW).free < 20 * 1024**3:
        raise RuntimeError("Less than 20 GiB free in the target filesystem")

    snapshot_download(
        repo_id=source["repo"],
        repo_type="dataset",
        revision=source["revision"],
        allow_patterns=source["patterns"],
        local_dir=str(target),
        max_workers=4,
    )
    missing = [relative for relative in expected if not (target / relative).is_file()]
    if missing:
        raise RuntimeError(f"Snapshot is incomplete: {len(missing)} expected files missing")
    files = []
    for relative in expected:
        path = target / relative
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": file_digest(path)})
    manifest.update(
        status="complete",
        completed_utc=utc_now(),
        files=files,
        total_bytes=sum(item["bytes"] for item in files),
    )
    write_json(marker, manifest)
    return {"id": name, "status": "complete", "files": len(files), "bytes": manifest["total_bytes"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Dataset IDs from sources.json; default: all")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    sources = catalog["datasets"]
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {source["id"] for source in sources}
        if unknown:
            parser.error("Unknown dataset IDs: " + ", ".join(sorted(unknown)))
        sources = [source for source in sources if source["id"] in wanted]
    sources.sort(key=lambda source: source["id"] in SLOWER_DATASETS)
    RAW.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    results = []
    for index, source in enumerate(sources, 1):
        print(f"[{index}/{len(sources)}] {source['id']}: starting", flush=True)
        try:
            result = download_one(api, source)
        except Exception as exc:
            # Strip signed URL queries from network errors before recording them.
            message = str(exc).split("?")[0].replace("\n", " ")[:300]
            result = {"id": source["id"], "status": "failed", "error": type(exc).__name__ + ": " + message}
        results.append(result)
        write_json(RAW / "_download_summary.json", {"updated_utc": utc_now(), "datasets": results})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if all(item["status"] == "complete" for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
