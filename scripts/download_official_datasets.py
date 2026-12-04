"""Acquire configured datasets directly from their publishers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "configs" / "data" / "direct_sources.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(source: dict) -> dict:
    target = RAW / source["id"]
    marker = target / "SOURCE.json"
    previous = {}
    if target.exists() and any(target.iterdir()):
        if not marker.is_file():
            raise RuntimeError("Destination already contains files without a SOURCE.json marker")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("id") != source["id"]:
            raise RuntimeError("Destination belongs to a different source")
    previous_files = {item["name"]: item for item in previous.get("files", [])}
    if previous.get("status") == "complete":
        configured = {(item["name"], item["url"]) for item in source["files"]}
        recorded = {(item["name"], item["url"]) for item in previous.get("files", [])}
        if configured != recorded:
            raise RuntimeError("Completed destination has a different source file list")
        for item in previous_files.values():
            path = target / item["name"]
            if not path.is_file() or digest_file(path) != item["sha256"]:
                raise RuntimeError(f"Completed destination failed checksum: {item['name']}")
        return {"id": source["id"], "status": "complete", "bytes": previous["total_bytes"], "reused": True}
    target.mkdir(parents=True, exist_ok=True)
    manifest = {
        "id": source["id"], "status": "downloading", "started_utc": now(),
        "license": source["license"], "license_note": source["note"],
        "card_url": source["card_url"], "files": [],
    }
    write_json(marker, manifest)
    for item in source["files"]:
        destination = target / item["name"]
        temporary = target / (item["name"] + ".part")
        recorded = previous_files.get(item["name"])
        if destination.exists():
            if (not recorded or recorded.get("url") != item["url"]
                    or not destination.is_file() or digest_file(destination) != recorded.get("sha256")):
                raise RuntimeError(f"Existing destination is not a verified prior download: {item['name']}")
            manifest["files"].append(recorded)
            write_json(marker, manifest)
            continue
        request = urllib.request.Request(
            item["url"], headers={"User-Agent": "academic-research-dataset-downloader/1.0"}
        )
        for attempt in range(3):
            try:
                digest = hashlib.sha256()
                size = 0
                with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
                    if response.status != 200:
                        raise RuntimeError(f"Unexpected HTTP status for {item['name']}: {response.status}")
                    expected = response.headers.get("Content-Length")
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                    if expected is not None and size != int(expected):
                        raise RuntimeError(f"Incomplete download: {item['name']}")
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        os.replace(temporary, destination)
        manifest["files"].append(
            {"name": item["name"], "url": item["url"], "bytes": size, "sha256": digest.hexdigest()}
        )
        write_json(marker, manifest)
    manifest["status"] = "complete"
    manifest["completed_utc"] = now()
    manifest["total_bytes"] = sum(item["bytes"] for item in manifest["files"])
    write_json(marker, manifest)
    return {"id": source["id"], "status": "complete", "bytes": manifest["total_bytes"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Source IDs from direct_sources.json; default: all")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    sources = json.loads(CONFIG.read_text(encoding="utf-8"))["sources"]
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {source["id"] for source in sources}
        if unknown:
            parser.error("Unknown source IDs: " + ", ".join(sorted(unknown)))
        sources = [source for source in sources if source["id"] in wanted]
    results = []
    for source in sources:
        print(source["id"] + ": starting", flush=True)
        try:
            result = acquire(source)
        except Exception as exc:
            message = str(exc).split("?")[0].replace("\n", " ")[:300]
            result = {"id": source["id"], "status": "failed", "error": type(exc).__name__ + ": " + message}
        results.append(result)
        write_json(RAW / "_official_download_summary.json", {"updated_utc": now(), "datasets": results})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if all(item["status"] == "complete" for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
