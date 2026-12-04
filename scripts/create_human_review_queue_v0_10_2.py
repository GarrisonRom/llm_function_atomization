#!/usr/bin/env python3
"""Create a deterministic, blinded-to-prior-notes queue for an external reviewer."""
from __future__ import annotations

import collections
import datetime
import hashlib
import heapq
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
VERSION=ROOT/"data/processed/functional_atoms/v0.10.2"
OUT=ROOT/"outputs/data_audits/functional_atoms_v0_10_2"
QUEUE=OUT/"human_review_queue.jsonl"
MANIFEST=OUT/"human_review_queue_manifest.json"
SEED="external-review-stratified-v0102-2026-11-15"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def stratum(q,a):
    function=q["function_id"]
    if function in ("multilingual_exact_span_redaction","math_word_problem_multilingual"):
        return function+"/"+q["language"]
    if function=="multi_constraint_choice_or_abstain":return function+"/"+a["reference"]["reason"]
    if function=="executable_python_repair_synthetic":return function+"/kind_"+str(int(q["sample_id"].rsplit(":",1)[1])%8)
    return function


def main():
    if QUEUE.exists() or MANIFEST.exists():raise FileExistsError("Review queue already exists")
    version=json.loads((VERSION/"manifest.json").read_text(encoding="utf-8"))
    for rel in ("final_test/requests.jsonl","final_test/references.jsonl"):
        if digest(VERSION/rel)!=version["test_artifacts_sha256"][rel]:raise ValueError("Test hash mismatch")
    heaps=collections.defaultdict(list)
    with (VERSION/"final_test/requests.jsonl").open(encoding="utf-8") as q, \
         (VERSION/"final_test/references.jsonl").open(encoding="utf-8") as a:
        for qline,aline in zip(q,a,strict=True):
            request,reference=json.loads(qline),json.loads(aline)
            if request["sample_id"]!=reference["sample_id"]:raise ValueError("Pair mismatch")
            key=stratum(request,reference)
            rank=int(hashlib.sha256((SEED+"|"+request["sample_id"]).encode()).hexdigest(),16)
            item=(-rank,request["sample_id"],request,reference)
            bucket=heaps[key]
            if len(bucket)<32:heapq.heappush(bucket,item)
            elif item[0]>bucket[0][0]:heapq.heapreplace(bucket,item)
    used_groups=set(); selected=[]; counts={}
    for key,bucket in sorted(heaps.items()):
        n=0
        for _,sid,request,reference in sorted(bucket,reverse=True):
            groups=set(reference.get("group_keys",[]))
            if not groups or groups&used_groups:continue
            used_groups.update(groups); n+=1
            selected.append({"stratum":key,"sample_id":sid,"task":request,"reference":reference["reference"],
                             "source":reference.get("source"),"group_keys":sorted(groups),
                             "human_reviewer":None,"review_date":None,"decision":"pending","evidence":None,"notes":None})
            if n==2:break
        counts[key]=n
    with QUEUE.open("x",encoding="utf-8",newline="\n") as out:
        for row in selected:out.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    result={"status":"pending_external_human_review", "created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed":SEED,"dataset_manifest_sha256":digest(VERSION/"manifest.json"),"queue_sha256":digest(QUEUE),
        "record_count":len(selected),"per_stratum":counts,"selection":"Up to two per stratum by seeded hash, excluding previously selected known groups.",
        "review_instructions":"Review each task and reference against the supplied evidence and task contract; record reviewer/date, evidence and uncertainty. Do not execute untrusted benchmark code. Do not use these examples for training or prompt selection.",
        "limits":["Known group disjointness is not proof of independent source authorship or absence of near duplicates.","The queue contains test references and must be kept out of training and prompt/Skill development."]}
    MANIFEST.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("HUMAN_REVIEW_QUEUE",len(selected),"STRATA",len(counts),flush=True)


if __name__=="__main__":main()
