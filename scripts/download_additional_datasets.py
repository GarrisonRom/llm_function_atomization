"""Download the separately pinned v0.7 research candidates without overwriting other manifests."""
import json
import os
from pathlib import Path

import download_datasets as existing
from huggingface_hub import HfApi


def main():
    path = existing.ROOT / "configs/data/additional_sources_v0_7.json"
    config = json.loads(path.read_text(encoding="utf-8"))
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
        print(json.dumps(result, ensure_ascii=False), flush=True)
    existing.write_json(existing.RAW / "_additional_download_summary_v0_7.json",
                        {"updated_utc": existing.utc_now(), "datasets": results})
    if any(r["status"] != "complete" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
