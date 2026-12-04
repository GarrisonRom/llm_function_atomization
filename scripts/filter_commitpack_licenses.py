"""Create a Python CommitPackFT subset based on reported permissive licenses."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "raw" / "commitpackft_python" / "data" / "python" / "data.jsonl"
DESTINATION = ROOT / "data" / "processed" / "commitpackft_python_permissive"
ALLOWED = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "isc", "cc0-1.0", "unlicense", "artistic-2.0",
}


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=False)
    output_path = DESTINATION / "data.jsonl"
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    observed: collections.Counter[str] = collections.Counter()
    retained: collections.Counter[str] = collections.Counter()
    with SOURCE.open("rb") as source, output_path.open("xb") as out:
        for line in source:
            source_hash.update(line)
            record = json.loads(line)
            license_name = str(record.get("license", "unknown")).lower()
            observed[license_name] += 1
            if license_name in ALLOWED:
                out.write(line)
                output_hash.update(line)
                retained[license_name] += 1
    manifest = {
        "source": "data/raw/commitpackft_python/data/python/data.jsonl",
        "source_sha256": source_hash.hexdigest(),
        "allowed_license_fields": sorted(ALLOWED),
        "counts_observed": dict(sorted(observed.items())),
        "counts_retained": dict(sorted(retained.items())),
        "records_retained": sum(retained.values()),
        "output_file": output_path.name,
        "output_sha256": output_hash.hexdigest(),
        "note": "Filtering uses the published per-record field; verify upstream repository and file-level terms before redistribution.",
    }
    (DESTINATION / "SOURCE.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"records_retained": manifest["records_retained"], "output_sha256": manifest["output_sha256"]}))


if __name__ == "__main__":
    main()
