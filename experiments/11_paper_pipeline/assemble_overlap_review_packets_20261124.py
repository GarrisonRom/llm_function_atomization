#!/usr/bin/env python3
"""Prepare one evidence record per existing duplicate/containment clue pair.

No classification, deletion, or split modification is performed.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
AUDITS = ROOT / "outputs/data_audits"
INPUTS = (AUDITS / "paper_dev_cross_input_overlap_20261124_v1",
          AUDITS / "paper_dev_cross_input_containment_20261124_v1")
OUT = AUDITS / "paper_existing_clues_review_packets_20261124_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).split())


def dereference(obj, pointer):
    result = obj
    for component in pointer.split("/"):
        component = component.replace("~1", "/").replace("~0", "~")
        result = result[int(component)] if isinstance(result, list) else result[component]
    if not isinstance(result, str):
        raise ValueError("referenced field is not text")
    return result


def main():
    pairs = {}
    required = defaultdict(set)
    manifests = {}
    for folder in INPUTS:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        clues = folder / "clues.jsonl.gz"
        if digest(clues) != manifest["clues_sha256"]:
            raise ValueError("clue file hash differs from its manifest")
        for relative, expected in manifest["inputs_sha256"].items():
            if digest(ROOT / relative) != expected:
                raise ValueError("source file changed since clue generation: " + relative)
        manifests[str(folder.relative_to(ROOT))] = digest(folder / "manifest.json")
        with gzip.open(clues, "rt", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                key = (r["development_text_sha256"], r["protected_text_sha256"])
                if key not in pairs:
                    pairs[key] = {"development_text_sha256": key[0], "protected_text_sha256": key[1],
                                  "development_locations": r["development_locations"],
                                  "protected_locations": r["protected_locations"], "scanners": []}
                else:
                    for name in ("development_locations", "protected_locations"):
                        if pairs[key][name] != r[name]:
                            raise ValueError("same text pair has inconsistent source locations")
                pairs[key]["scanners"].append({"directory": str(folder.relative_to(ROOT)).replace("\\", "/"),
                    "relation": r.get("relation"), "jaccard": r.get("jaccard")})
                for loc in r["development_locations"] + r["protected_locations"]:
                    required[loc["file"]].add(int(loc["line_1based"]))
    rows = {}
    for relative, numbers in required.items():
        for n, line in enumerate((ROOT / relative).open(encoding="utf-8"), 1):
            if n in numbers:
                rows[(relative, n)] = json.loads(line)
        if any((relative, n) not in rows for n in numbers):
            raise ValueError("referenced source line is missing")
    for key, pair in pairs.items():
        for side, locations, expected in (("development", pair["development_locations"], key[0]),
                                           ("protected", pair["protected_locations"], key[1])):
            found = []
            for loc in locations:
                row = rows[(loc["file"], int(loc["line_1based"]))]
                if row.get("sample_id") != loc["sample_id"]:
                    raise ValueError("sample id no longer matches clue")
                text = dereference(row, loc["field"])
                if hashlib.sha256(norm(text).encode("utf-8")).hexdigest() != expected:
                    raise ValueError("referenced normalized text differs from clue")
                found.append(text)
            if not found:
                raise ValueError("clue side has no source locations")
            pair[side + "_text_example"] = found[0]
        d, p = norm(pair["development_text_example"]), norm(pair["protected_text_example"])
        if d == p:
            relation = "equal"
        elif d in p:
            relation = "development_inside_protected"
        elif p in d:
            relation = "protected_inside_development"
        else:
            relation = "high_jaccard_or_other"
        pair["relation"] = relation
        pair["pair_id"] = key[0] + ":" + key[1]
        pair["review_status"] = "pending_direct_ai_review"
        pair["same_material"] = None
        pair["potential_answer_leakage"] = None
        pair["generic_template"] = None
        pair["proposed_action"] = "pending_review"
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / "evidence.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for key in sorted(pairs):
            f.write(json.dumps(pairs[key], ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {"status": "all_existing_clue_pairs_assembled_review_pending", "created_utc": datetime.now(timezone.utc).isoformat(),
                "pair_count": len(pairs), "input_manifests_sha256": manifests, "evidence_sha256": digest(path),
                "script_sha256": digest(Path(__file__)), "affected_files": len(required),
                "notes": ["Existing scans only; this does not add missing target, short-text, paraphrase or translation comparisons.",
                          "Locations may cover many samples; evidence text is one verified example per unique normalized pair.",
                          "All decisions remain pending; no data are deleted, approved, or reassigned."]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
