#!/usr/bin/env python3
"""Find auditable 5-gram Jaccard clues; do not delete or approve data."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import math
import shutil
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CANDIDATES = ROOT / "data/processed/gradient_process_candidates/matched_ultrafeedback_review_20261124_v1"
PROTECTED = [BASE / "gradient_capture/plan/private_selection.jsonl", BASE / "data_manifest/expert_train.jsonl"]
OUT = ROOT / "outputs/data_audits/ultrafeedback_near_duplicate_clues_20261124_v1"
NUM, DEN = 17, 20  # 0.85, represented exactly


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def grams(text):
    return {text[i:i + 5] for i in range(len(text) - 4)}


def strings(value, path="input"):
    if isinstance(value, str):
        if value.strip():
            yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            # JSON pointer escaping gives unambiguous paths even for unusual keys.
            yield from strings(child, path + "/" + str(key).replace("~", "~0").replace("/", "~1"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from strings(child, path + "/" + str(index))


def prefix(gs, frequency):
    ordered = sorted(gs, key=lambda gram: (frequency.get(gram, 0), gram))
    length = len(ordered) - (NUM * len(ordered) + DEN - 1) // DEN + 1
    return ordered[:length]


def qualifying(a, b):
    if DEN * min(len(a), len(b)) < NUM * max(len(a), len(b)):
        return None
    intersection = len(a & b)
    union = len(a) + len(b) - intersection
    if union and DEN * intersection >= NUM * union:
        return intersection, union
    return None


def main():
    manifest_path = CANDIDATES / "manifest.json"
    source = CANDIDATES / "candidate_materials.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if digest(source) != manifest["output_sha256"][source.name]:
        raise ValueError("candidate input hash differs from source manifest")
    for path in PROTECTED:
        if digest(path) != manifest["protected_files_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError("protected input changed since candidate preparation: " + str(path))
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError("disk reserve below 35 GiB")

    stats = Counter()
    candidates = []
    seen_ids = set()
    with source.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            material_id = row["material_id"]
            if material_id in seen_ids:
                raise ValueError("duplicate candidate material_id")
            seen_ids.add(material_id)
            variants = row["source_variants"]
            if not variants:
                raise ValueError("empty variants")
            texts = {norm(v["input"]["original_instruction"]) for v in variants}
            if len(texts) != 1:
                raise ValueError("source variants disagree after normalization")
            text = texts.pop()
            if material_id != "ultrafeedback-sha256:" + text_hash(text):
                raise ValueError("material hash mismatch")
            gs = grams(text)
            if not gs:
                stats["candidate_shorter_than_five_chars"] += 1
            candidates.append({"material_id": material_id, "hash": text_hash(text),
                               "source_sample_ids": [v["sample_id"] for v in variants], "grams": gs})
    if len(candidates) != manifest["group_counts"]["candidate_groups"]:
        raise ValueError("unexpected candidate count")
    # A gram's document frequency is computed from candidate materials, without labels.
    frequency = Counter(g for c in candidates for g in c["grams"])
    index = defaultdict(list)
    for idx, candidate in enumerate(candidates):
        if candidate["grams"]:
            for gram in prefix(candidate["grams"], frequency):
                index[gram].append(idx)

    OUT.mkdir(parents=True, exist_ok=False)
    hits_path = OUT / "near_duplicate_clues.jsonl.gz"
    # Repeat appearances in the same or another protected manifest are aggregated by
    # normalized input string while retaining every row/field location.
    protected = {}
    for path in PROTECTED:
        relative = str(path.relative_to(ROOT)).replace("\\", "/")
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                row = json.loads(line)
                stats["protected_rows_scanned"] += 1
                for field, raw in strings(row.get("input")):
                    stats["protected_nonempty_strings_scanned"] += 1
                    text = norm(raw)
                    if len(text) < 5:
                        stats["protected_strings_shorter_than_five_chars"] += 1
                        continue
                    hash_value = text_hash(text)
                    if hash_value not in protected:
                        protected[hash_value] = {"text": text, "locations": []}
                    elif protected[hash_value]["text"] != text:
                        raise ValueError("SHA256 collision")
                    protected[hash_value]["locations"].append({"manifest": relative,
                        "line_1based": line_no, "field": field,
                        "sample_id": row.get("sample_id"), "material_group_id": row.get("material_group_id"),
                        "source_dataset": row.get("source_dataset"), "partition": row.get("partition")})
    stats["protected_unique_normalized_strings_compared"] = len(protected)

    def retrieve(gs):
        result = set()
        for gram in prefix(gs, frequency):
            result.update(index.get(gram, ()))
        return result

    with gzip.open(hits_path, "wt", encoding="utf-8", newline="\n") as output:
        # Compare all candidate-candidate pairs to avoid an index-based omission here.
        for i, a in enumerate(candidates):
            for b in candidates[i + 1:]:
                if not a["grams"] or not b["grams"]:
                    continue
                stats["candidate_candidate_pairs_compared"] += 1
                overlap = qualifying(a["grams"], b["grams"])
                if overlap is None:
                    continue
                inter, union = overlap
                output.write(json.dumps({"comparison": "candidate_candidate", "candidate_material_id": a["material_id"],
                    "other_candidate_material_id": b["material_id"], "candidate_source_sample_ids": a["source_sample_ids"],
                    "other_source_sample_ids": b["source_sample_ids"], "intersection_grams": inter,
                    "union_grams": union, "jaccard": inter / union, "status": "needs_semantic_review"},
                    ensure_ascii=False) + "\n")
                stats["candidate_candidate_clues"] += 1
        for other_hash in sorted(protected):
            other = protected[other_hash]
            other_grams = grams(other["text"])
            candidates_to_check = retrieve(other_grams)
            stats["candidate_protected_prefix_pairs"] += len(candidates_to_check)
            for idx in sorted(candidates_to_check):
                candidate = candidates[idx]
                overlap = qualifying(candidate["grams"], other_grams)
                if overlap is None:
                    continue
                inter, union = overlap
                output.write(json.dumps({"comparison": "candidate_protected", "candidate_material_id": candidate["material_id"],
                    "candidate_source_sample_ids": candidate["source_sample_ids"], "protected_text_sha256": other_hash,
                    "protected_locations": other["locations"], "intersection_grams": inter, "union_grams": union,
                    "jaccard": inter / union, "status": "needs_semantic_review"}, ensure_ascii=False) + "\n")
                stats["candidate_protected_clues_unique_text"] += 1
                stats["candidate_protected_clue_locations"] += len(other["locations"])
    summary = {"status": "complete_clues_only_not_semantic_deduplication", "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "NFKC+whitespace; distinct Unicode character 5-grams; exact Jaccard >= 17/20",
        "candidate_group_count": len(candidates), "counts": dict(stats),
        "inputs_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in [source, manifest_path, *PROTECTED]},
        "script_sha256": digest(Path(__file__)), "clues_sha256": digest(hits_path),
        "limitations": ["only candidate prompts vs each other and input strings in two protected manifests",
            "character near-duplicates are not semantic equivalence; no automatic deletion",
            "paraphrases and translations can escape detection", "shorter than five normalized characters are excluded",
            "source rights, scoring contracts, train/test isolation and semantic quality remain unverified"]}
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
