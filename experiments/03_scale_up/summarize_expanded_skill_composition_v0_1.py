#!/usr/bin/env python3
"""Compare direct and composed Skill decisions on matched development cases."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import summarize_paired_v0_1 as paired

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/expanded_skill_composition_v0_1"


def main():
    folder = OUTPUT / "skill_composition"
    dest = OUTPUT / "paired_candidate_validation_v0_1.json"
    if dest.exists():
        raise FileExistsError(dest)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    provenance = json.loads((folder / "run_provenance.json").read_text(encoding="utf8"))
    if metrics.get("status") != "complete" or provenance.get("status") != "complete":
        raise ValueError("Composition metrics or provenance incomplete")
    direct, combined = [[json.loads(line) for line in (folder / f"{name}_predictions.jsonl").open(encoding="utf8")]
                        for name in ("direct", "combined")]
    ids = [row["sample_id"] for row in direct]
    source = OUTPUT / "data/choose_candidate_validation.jsonl"
    manifest_path = OUTPUT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if (hashlib.sha256(manifest_path.read_bytes()).hexdigest() != provenance["data_manifest_sha256"] or
            hashlib.sha256(source.read_bytes()).hexdigest() != manifest["files"][source.name]["sha256"]):
        raise ValueError("Composition data changed after evaluation")
    expected_ids = [json.loads(line)["sample_id"] for line in source.open(encoding="utf8")]
    if not ids or len(ids) != len(set(ids)) or ids != expected_ids or ids != [row["sample_id"] for row in combined]:
        raise ValueError("Direct and composed prediction IDs differ")
    if any(row.get("status") not in ("verified", "needs_review") for row in direct + combined):
        raise ValueError("Unexpected composition status")
    if metrics["direct"]["n"] != len(ids) or metrics["combined"]["n"] != len(ids):
        raise ValueError("Composition sample count mismatch")
    a = [row["status"] == "verified" and bool(row["proxy_success"]) for row in combined]
    b = [row["status"] == "verified" and bool(row["proxy_success"]) for row in direct]
    if sum(a) != metrics["combined"]["verified_proxy_success"] or sum(b) != metrics["direct"]["verified_proxy_success"]:
        raise ValueError("Composition recorded proxy count mismatch")
    comparison = paired.compare(a, b, np.random.default_rng(20261115), 10000)
    result = {"status": "complete", "split": "candidate_validation", "comparison": "combined_minus_direct",
              "paired_verified_proxy_success": comparison, "direct": metrics["direct"], "combined": metrics["combined"],
              "preflight_pass": metrics["preflight_pass"], "data_manifest_sha256": provenance["data_manifest_sha256"],
              "protocol_sha256": provenance["protocol_sha256"], "starting_adapters": provenance["starting_adapters"],
              "limitations": ["Synthetic tables only; the same input-derived checker calculates the decision.",
                              "Explanation semantic adequacy is not automatically checked.",
                              "Post-hoc development analysis; one model seed and a single fixed workflow.",
                              "Intervals resample cases rather than independently trained models."]}
    with dest.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("EXPANDED_SKILL_PAIRED_COMPLETE", json.dumps({"n": len(ids), "comparison": comparison}), flush=True)


if __name__ == "__main__":
    main()
