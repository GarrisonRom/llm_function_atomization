#!/usr/bin/env python3
"""Save a small, reproducible preview drawn exclusively from supplement training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
VERSION=ROOT/"data/processed/functional_atoms/v0.10.1"
OUTPUT=ROOT/"outputs/data_audits/functional_atoms_v0_10_1/training_examples.jsonl"
SEED="v0101-training-preview-2026-11-15"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def key(row):
    fn=row["function_id"]
    if fn=="multi_constraint_choice_or_abstain":return fn+"/"+row["reference"]["reason"]
    if fn=="executable_python_repair_synthetic":
        kind=int(row["sample_id"].rsplit(":",1)[1])%8
        return fn+"/kind_"+str(kind) if kind in (0,1,7) else None
    if fn=="multilingual_exact_span_redaction":return fn+"/"+row["language"] if row["language"] in ("en","ar","ja") else None
    return fn if fn in ("itemized_response_check_anli","itemized_response_check_scifact","itemized_response_check_synthetic") else None


def main():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    manifest=json.loads((VERSION/"manifest.json").read_text(encoding="utf-8"))
    source=VERSION/"master/candidate_train.jsonl"
    if digest(source)!=manifest["artifacts_sha256"]["master/candidate_train.jsonl"]:raise ValueError("Training file hash mismatch")
    selected={}
    with source.open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line); category=key(row)
            if category is None:continue
            rank=hashlib.sha256((SEED+"|"+row["sample_id"]).encode()).hexdigest()
            if category not in selected or rank<selected[category][0]:selected[category]=(rank,row)
    with OUTPUT.open("x",encoding="utf-8",newline="\n") as out:
        for category,(_,row) in sorted(selected.items()):
            out.write(json.dumps({"preview_stratum":category,"sample":row},ensure_ascii=False)+"\n")
    print("TRAINING_PREVIEW",len(selected),"SHA256",digest(OUTPUT),flush=True)


if __name__=="__main__":main()
