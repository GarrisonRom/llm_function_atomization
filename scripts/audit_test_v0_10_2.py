#!/usr/bin/env python3
"""Recheck the curated test view against both frozen inputs and review policy."""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/processed/functional_atoms/v0.9.1"
SUPPLEMENT = ROOT / "data/processed/functional_atoms/v0.10.1"
VERSION = ROOT / "data/processed/functional_atoms/v0.10.2"
POLICY = ROOT / "configs/data/test_reference_quarantine_v0_10_2.json"
REVIEW = ROOT / "outputs/data_audits/functional_atoms_v0_10_1/test_reference_review.json"
OUT = ROOT / "outputs/data_audits/functional_atoms_v0_10_2"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def pairs(folder):
    with (folder/"final_test/requests.jsonl").open(encoding="utf-8") as q, \
         (folder/"final_test/references.jsonl").open(encoding="utf-8") as a:
        for x,y in zip(q,a,strict=True):
            request, reference=json.loads(x),json.loads(y)
            if request["sample_id"] != reference["sample_id"]:raise ValueError("test pair mismatch")
            yield request,reference


def signature(request,reference):
    value=json.dumps([request,reference],ensure_ascii=False,sort_keys=True,separators=(",",":"))
    return hashlib.sha256(value.encode()).hexdigest()


def has_hidden_test(value):
    if isinstance(value,dict):return any(k=="hidden_tests" or has_hidden_test(v) for k,v in value.items())
    if isinstance(value,list):return any(has_hidden_test(x) for x in value)
    return False


def main():
    if OUT.exists():raise FileExistsError(OUT)
    manifest=json.loads((VERSION/"manifest.json").read_text(encoding="utf-8"))
    policy=json.loads(POLICY.read_text(encoding="utf-8"))
    review=json.loads(REVIEW.read_text(encoding="utf-8"))
    issues,examples=collections.Counter(),collections.defaultdict(list)
    def issue(name,item):
        issues[name]+=1
        if len(examples[name])<5:examples[name].append(item)
    for path,key in ((PARENT/"manifest.json","parent_manifest_sha256"),(SUPPLEMENT/"manifest.json","supplement_manifest_sha256"),
                     (POLICY,"quarantine_policy_sha256"),(REVIEW,"review_sha256")):
        if digest(path)!=manifest[key]:issue("input_hash_mismatch",str(path))
    for rel,expected in manifest["test_artifacts_sha256"].items():
        if digest(VERSION/rel)!=expected:issue("output_hash_mismatch",rel)
    source_rows={(x["dataset_id"],x["source_file"],x["source_row_index"]) for x in policy["parent_source_records"]}
    direct_parent=set(policy["parent_sample_ids"]);direct_supp=set(policy["supplement_sample_ids"])
    expected,excluded={},set()
    for request,reference in pairs(PARENT):
        source=reference.get("source",{}); key=(source.get("dataset_id"),source.get("source_file"),source.get("source_row_index"))
        sid=request["sample_id"]
        if sid in direct_parent or key in source_rows:excluded.add(sid)
        else:expected[sid]=signature(request,reference)
    for request,reference in pairs(SUPPLEMENT):
        sid=request["sample_id"]; parents=set(reference.get("construction",{}).get("parent_sample_ids",[]))
        if sid in direct_supp or parents & excluded:excluded.add(sid)
        elif sid in expected:issue("duplicate_input_id",sid)
        else:expected[sid]=signature(request,reference)
    found={};counts=collections.Counter()
    for request,reference in pairs(VERSION):
        sid=request["sample_id"]
        if sid in found:issue("duplicate_output_id",sid)
        found[sid]=signature(request,reference)
        counts[(request["operation"],request["function_id"])]+=1
        if has_hidden_test(request):issue("hidden_test_in_request",sid)
        if sid in excluded:issue("quarantined_item_in_output",sid)
        if expected.get(sid)!=found[sid]:issue("output_not_identical_to_expected_source",sid)
    for sid in expected.keys()-found.keys():issue("expected_item_missing",sid)
    flagged={x["sample_id"] for x in review["reviewed_records"] if x["status"] in
             {"needs_review","unable_to_verify","incorrect_reference","source_quality_issue"}}
    for sid in flagged:
        if sid not in excluded:issue("flagged_review_sample_not_quarantined",sid)
    if len(found)!=manifest["test_records"] or len(excluded)!=manifest["quarantined_test_records"]:
        issue("manifest_count_mismatch","counts")
    OUT.mkdir(parents=True)
    result={"status":"automated_checks_only_not_human_review","created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_manifest_sha256":digest(VERSION/"manifest.json"),"test_records":len(found),"quarantined_records":len(excluded),
        "flagged_sample_records":len(flagged),"unquarantined_flagged_records":sum(sid not in excluded for sid in flagged),
        "counts":{"/".join(k):v for k,v in sorted(counts.items())},"issues":dict(issues),"issue_examples":dict(examples),
        "limits":["Input data and most references are not independently human validated.",
                  "Exclusion based on a small assistant sample does not certify the rest of the test set.",
                  "This audit verifies the test view and previously checked links, not semantic truth or pretraining independence."]}
    (OUT/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("AUDIT_CURATED_TEST",len(found),"EXCLUDED",len(excluded),"ISSUES",sum(issues.values()),flush=True)
    if issues:sys.exit(1)


if __name__=="__main__":main()
