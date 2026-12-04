#!/usr/bin/env python3
"""Create review-only same-material candidates from preserved UltraFeedback annotations."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review"
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
OUT = ROOT / "data/processed/gradient_process_candidates/matched_ultrafeedback_review_20261124_v1"
PROTECTED = [BASE / "gradient_capture/plan/private_selection.jsonl", BASE / "data_manifest/expert_train.jsonl"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def fingerprint(text):
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def strings(obj):
    if isinstance(obj, str):
        if obj.strip():
            yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from strings(value)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main():
    manifest = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    src = SRC / "unlinked_review_only.jsonl.gz"
    if manifest["status"] != "unreviewed_process_candidates_review_only_not_training" or sha(src) != manifest["files"][src.name]["sha256"]:
        raise ValueError("source candidate or manifest changed")
    if shutil.disk_usage(BASE).free < 35 * 1024**3:
        raise RuntimeError("disk reserve unavailable")
    protected_hashes = set()
    protected_rows = 0
    for path in PROTECTED:
        for row in read_jsonl(path):
            protected_rows += 1
            protected_hashes.update(fingerprint(s) for s in strings(row.get("input")))
    grouped = defaultdict(list)
    stats = Counter()
    with gzip.open(src, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            stats["source_rows"] += 1
            if not {"judge", "choose"}.issubset(set(row.get("operation_candidates", []))):
                stats["missing_both_heuristic_operation_flags"] += 1
                continue
            prompt = row.get("input", {}).get("original_instruction")
            completions = row.get("original_completions_and_annotations", [])
            if not isinstance(prompt, str) or not norm(prompt) or not isinstance(completions, list):
                stats["missing_prompt_or_completions"] += 1
                continue
            usable = [c for c in completions if isinstance(c, dict) and isinstance(c.get("response"), str)
                      and len(c["response"].strip()) >= 20]
            if len({norm(c["response"]) for c in usable}) < 2:
                stats["fewer_than_two_distinct_nonempty_completions"] += 1
                continue
            if not any(isinstance(c.get("critique"), str) and len(c["critique"].strip()) >= 20 for c in usable):
                stats["missing_critique"] += 1
                continue
            grouped[fingerprint(prompt)].append(row)
            stats["qualifying_source_rows"] += 1
    if not grouped:
        raise ValueError("no candidate materials")
    OUT.mkdir(parents=True, exist_ok=False)
    paths = {"candidate": OUT / "candidate_materials.jsonl", "protected_exact": OUT / "protected_exact.jsonl"}
    counts = Counter()
    handles = {key: path.open("x", encoding="utf-8", newline="\n") for key, path in paths.items()}
    try:
        for material_hash, variants in sorted(grouped.items()):
            variants.sort(key=lambda r: r["sample_id"])
            protected = material_hash in protected_hashes
            bucket = "protected_exact" if protected else "candidate"
            record = {"material_id": "ultrafeedback-sha256:" + material_hash,
                      "material_normalization": "unicode NFKC and whitespace collapse; case preserved",
                      "source_dataset": "openbmb/UltraFeedback",
                      "source_variants": variants,
                      "functional_opportunities": {"produce": "upstream generated answers are candidates, no reference chosen",
                          "judge": "upstream critiques and ratings are weak unverified evidence",
                          "choose": "multiple upstream answers exist; no preference or unique answer approved",
                          "change": "no verified edited target; cannot be treated as a training view"},
                      "known_protected_input_exact_match": protected,
                      "status": "review_only_no_final_partition_no_training_approval",
                      "limitations": ["heuristic operation flags do not verify semantic task quality",
                          "underlying prompt and completion rights not independently checked",
                          "exact comparison does not detect cross-source paraphrases or translations",
                          "upstream model annotations can contradict each other or the task"]}
            handles[bucket].write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[bucket + "_groups"] += 1
            counts[bucket + "_source_variants"] += len(variants)
            if len(variants) > 1:
                counts[bucket + "_groups_with_multiple_source_variants"] += 1
    finally:
        for handle in handles.values():
            handle.close()
    report = {"status": "review_only_no_final_partition_no_training_approval", "created_utc": datetime.now(timezone.utc).isoformat(),
              "source_sha256": sha(src), "source_manifest_sha256": sha(SRC / "manifest.json"),
              "protected_files_sha256": {str(p.relative_to(ROOT)): sha(p) for p in PROTECTED},
              "protected_rows_scanned": protected_rows, "protected_nonempty_input_string_hashes": len(protected_hashes),
              "filter_counts": dict(stats), "group_counts": dict(counts),
              "output_sha256": {p.name: sha(p) for p in paths.values()}, "script_sha256": sha(Path(__file__)),
              "limitations": ["only current gradient and expert input strings receive new exact matching",
                  "earlier source unlinked status covered earlier protected data, not necessarily all later data",
                  "no near-duplicate, paraphrase, cross-language, license or semantic approval",
                  "no verified edit target or artificially assigned preference"]}
    (OUT / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
