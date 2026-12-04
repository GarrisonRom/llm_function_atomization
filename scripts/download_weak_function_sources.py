#!/usr/bin/env python3
"""Download pinned candidate sources for weak functional categories."""
import json
import os

import download_datasets as existing
from huggingface_hub import HfApi


def main():
    config = json.loads((existing.ROOT / "configs/data/weak_function_sources_v0_8.json").read_text(encoding="utf-8"))
    existing.RAW.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    results = []
    for source in config["datasets"]:
        print("DOWNLOADING", source["id"], flush=True)
        try:
            result = existing.download_one(api, source)
        except Exception as exc:
            result = {"id": source["id"], "status": "failed",
                      "error": type(exc).__name__ + ": " + str(exc).split("?")[0].replace("\n", " ")[:300]}
        results.append(result)
        existing.write_json(existing.RAW / "_weak_download_summary_v0_8.json",
                            {"updated_utc": existing.utc_now(), "datasets": results})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if any(x["status"] != "complete" for x in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
