#!/usr/bin/env python3
"""Audit frozen pilot contracts and baseline preference construction."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import pilot_eval_v0_2 as evaluator


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def main():
    root=ROOT/"outputs/experiments/pilot_four_operations_v0_1";data=root/"data"
    manifest=json.loads((data/"manifest.json").read_text(encoding="utf8"))
    destination=root/"data_audit_v0_2.json"
    if destination.exists():raise FileExistsError(destination)
    groups=collections.defaultdict(set);issues=collections.Counter();counts=collections.Counter()
    for split in ("candidate_train","candidate_validation"):
        for op in ("produce","judge","choose","change"):
            path=data/f"{op}_{split}.jsonl"
            if digest(path)!=manifest["files"][path.name]["sha256"]:issues["data_hash_mismatch"]+=1
            ids=set()
            for line in path.open(encoding="utf8"):
                row=json.loads(line);counts[f"{op}/{split}"]+=1
                if row["sample_id"] in ids:issues["duplicate_id"]+=1
                ids.add(row["sample_id"]);groups[split].update(row["group_keys"])
                result=evaluator.evaluate(row,row["target"])
                if not result["strict_success"]:issues["target_fails_reference_check"]+=1
                if op=="choose" and evaluator.infer_choice(row["context"]["case"])!=(row["context"]["decision"],row["context"]["reason"]):
                    issues["choice_independent_rule_mismatch"]+=1
                if op in ("judge","choose","change"):
                    if not row.get("rejected") or evaluator.evaluate(row,row["rejected"])["strict_success"]:
                        issues["dpo_rejected_passes"]+=1
                if op=="change" and json.dumps(row["context"]["hidden_tests"],ensure_ascii=False,separators=(",",":")) in row["instruction"]:
                    issues["hidden_test_exposed_in_prompt"]+=1
    overlap=groups["candidate_train"]&groups["candidate_validation"]
    if overlap:issues["known_group_cross_split"]=len(overlap)
    report={"status":"automated_contract_checks_only","data_manifest_sha256":digest(data/"manifest.json"),
            "counts":dict(counts),"known_group_cross_split_count":len(overlap),"issues":dict(issues),
            "limits":["This checks synthetic contracts and source answer matching, not semantic correctness or rights.",
                      "DPO negatives are rule-produced and may be easier than natural model errors.",
                      "Neither this audit nor the pilot opens the final test set."]}
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("PILOT_DATA_AUDIT",json.dumps(report),flush=True)
    if issues:sys.exit(1)


if __name__=="__main__":main()
