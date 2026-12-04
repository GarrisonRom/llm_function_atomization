#!/usr/bin/env python3
"""Freeze synthetic/source-key preference pairs for matched DPO/SFT comparisons."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_train_v0_1 as common

DATA = ROOT / "outputs/experiments/scale_four_operations_v0_1/data"
DEST = ROOT / "outputs/experiments/scale_four_operations_v0_1/pair_data"
SEED = "scale-pair-v1-20261115"
QUOTAS = {"produce": {"number": 1200}, "judge": {"table_judge": 1200},
          "choose": {"table_choice": 600, "mcq": 600}, "change": {"python": 600, "redact": 600}}


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    selected = {}
    for op, quotas in QUOTAS.items():
        source = DATA / f"{op}_candidate_train.jsonl"
        if common.digest(source) != manifest["files"][source.name]["sha256"]: raise ValueError("Data hash mismatch")
        rows = [json.loads(line) for line in source.open(encoding="utf8")]
        rows.sort(key=lambda r: hashlib.sha256((SEED + "|" + r["sample_id"]).encode()).hexdigest())
        counts = {kind: 0 for kind in quotas}; chosen = []
        for row in rows:
            kind = row["task_kind"]
            if kind not in quotas or counts[kind] >= quotas[kind] or not row.get("rejected"): continue
            if row["target"] == row["rejected"]: continue
            if not evaluation.score(row, row["target"])["proxy_success"]: continue
            if evaluation.score(row, row["rejected"])["proxy_success"]: continue
            chosen.append(row); counts[kind] += 1
        selected[op] = chosen
        print("SCALE_PAIRS_SELECTED", op, json.dumps(counts), flush=True)
        if any(counts[k] < quotas[k] for k in quotas): raise ValueError(f"Not enough eligible pairs for {op}: {counts}")
    DEST.mkdir(parents=True)
    files = {}
    for op, rows in selected.items():
        path = DEST / f"{op}_train.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[path.name] = {"rows": len(rows), "sha256": common.digest(path), "task_kinds": QUOTAS[op]}
    meta = {"status": "complete", "seed": SEED, "generator_sha256": common.digest(Path(__file__)),
            "source_manifest_sha256": common.digest(DATA / "manifest.json"), "files": files,
            "limitations": ["Synthetic negatives or alternate source choices; not AI or human preferences.",
                            "For MCQ and arithmetic the source reference is a candidate label, not independently verified truth.",
                            "Python only requires the original to fail the finite supplied tests; tests cannot prove correctness.",
                            "No validation or final-test examples enter preference training."]}
    (DEST / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_PAIRS_COMPLETE", flush=True)


if __name__ == "__main__": main()
