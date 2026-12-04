#!/usr/bin/env python3
"""Freeze a small train/validation-only sample for the four-operation pilot."""
from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"configs/training/pilot_four_operations_v0_1.json"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))


def table_text(case):
    rows=[]
    for c in case["candidates"]:
        rows.append(" ".join([c["id"]]+[f"{k}={'null' if v is None else v}" for k,v in c.items() if k!="id"]))
    return "\n".join(rows)


def convert(row):
    fn=row["function_id"]; inp=row["input"]; ref=row["reference"]
    task=None; rejected=None
    if fn=="answer_from_given_passage" and row["source"]["dataset_id"]=="squad":
        passage=inp.get("passage",""); answer=ref.get("output_text",""); question=inp.get("question","")
        if not (150<=len(passage)<=1000 and 2<=len(answer)<=48 and answer in passage and passage.count(answer)==1 and question):return None
        task="produce"
        instruction=("Answer the question using only the passage. Return the shortest exact answer span from the passage, "
                     "with no explanation.\nPassage: "+passage+"\nQuestion: "+question)
        target=answer
        context={"passage":passage,"question":question,"answer":answer}
    elif fn=="itemized_response_check_synthetic":
        task="judge"; case=inp["case"]; statements=inp["candidate_response"]
        instruction=("For each statement, compare it with the table. A missing value is unknown. "
            "For every statement return one line: ITEM|LABEL|CANDIDATE.FIELD|VALUE. "
            "Use labels supported, contradicted, or insufficient_information; use null for a missing value. "
            "Return only the four lines.\nTable:\n"+table_text(case)+"\nStatements:\n"+
            "\n".join(f"{x['item_id']}: {x['text']}" for x in statements))
        lines=[]
        for x in ref["items"]:
            e=x["evidence"]; value="null" if e["observed"] is None else str(e["observed"])
            lines.append(f"{x['item_id']}|{x['label']}|{e['candidate_id']}.{e['field']}|{value}")
        target="\n".join(lines)
        pieces=lines[0].split("|");pieces[1]="contradicted" if pieces[1]=="supported" else "supported"
        rejected="\n".join(["|".join(pieces)]+lines[1:])
        context={"case":case,"statements":statements,"items":ref["items"]}
    elif fn=="multi_constraint_choice_or_abstain":
        task="choose";case=inp["case"];f=case["fields"];lim=case["limits"]
        instruction=(f"Check all candidates against {f['cost']} <= {lim['maximum_cost']}, "
            f"{f['minimum']} >= {lim['minimum_requirement']}, {f['maximum']} <= {lim['maximum_requirement']}. "
            "null means missing. If any candidate with no failed condition has a missing value, abstain with reason unknown. "
            "Otherwise if none satisfies all conditions, abstain with reason none. Otherwise choose the eligible candidate with the lowest cost, "
            "breaking equal costs by ID, with reason eligible. Return only DECISION|REASON; for abstention use ABSTAIN.\nTable:\n"+table_text(case))
        reason={"lowest_cost_eligible_then_id":"eligible","no_eligible_candidate":"none","insufficient_data":"unknown"}[ref["reason"]]
        decision=ref["decision"] if ref["decision"] is not None else "ABSTAIN"
        target=f"{decision}|{reason}"
        other=next((c["id"] for c in case["candidates"] if c["id"]!=decision),"ABSTAIN")
        rejected=f"{other}|eligible" if decision=="ABSTAIN" or other!="ABSTAIN" else "ABSTAIN|none"
        context={"case":case,"decision":decision,"reason":reason}
    elif fn=="executable_python_repair_synthetic":
        task="change"; spec=inp["specification"]; code=inp["original_code"];public=inp["public_tests"]
        instruction=("Repair the Python function according to the specification. Return only the complete function named solve.\n"
                     "Specification: "+spec+"\nOriginal code:\n"+code+"Public examples: "+compact(public))
        target=ref["corrected_code"].strip();rejected=code.strip()
        context={"specification":spec,"original_code":code,"public_tests":public,"hidden_tests":ref["hidden_tests"]}
    else:return None
    return {"sample_id":row["sample_id"],"operation":task,"group_keys":row["group_keys"],
            "language":row["language"],"source":row["source"],"instruction":instruction,
            "target":target,"rejected":rejected,"context":context}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args()
    out=Path(args.output)
    if not out.is_absolute():out=ROOT/out
    if out.exists():raise FileExistsError(out)
    cfg=json.loads(CONFIG.read_text(encoding="utf-8"));pm=ROOT/cfg["parent"];su=ROOT/cfg["supplement"]
    combined=json.loads((ROOT/cfg["dataset_manifest"]).read_text(encoding="utf-8"))
    if digest(pm/"manifest.json")!=combined["parent_manifest_sha256"] or digest(su/"manifest.json")!=combined["supplement_manifest_sha256"]:
        raise ValueError("Dataset version mismatch")
    for component in combined["train_and_validation_components"]:
        p=ROOT/component["path"]
        if digest(p)!=component["sha256"]:raise ValueError(f"Training component mismatch: {p}")
    buckets=collections.defaultdict(list);seen_by_split={}
    for split in ("candidate_train","candidate_validation"):
        cap=cfg["train_per_operation"] if split=="candidate_train" else cfg["validation_per_operation"]
        for folder in (pm,su):
            path=folder/"master"/(split+".jsonl")
            print("SCAN",split,folder.name,flush=True)
            with path.open(encoding="utf8") as f:
                for line in f:
                    row=json.loads(line);selected=convert(row)
                    if selected is None:continue
                    op=selected["operation"];rank=int(hashlib.sha256(f"{cfg['seed']}:{split}:{selected['sample_id']}".encode()).hexdigest(),16)
                    entry=(-rank,selected["sample_id"],selected);heap=buckets[(split,op)]
                    if len(heap)<cap*20:heapq.heappush(heap,entry)
                    elif entry[0]>heap[0][0]:heapq.heapreplace(heap,entry)
        selected_for_split={}
        for op in ("produce","judge","choose","change"):
            groups=set();selection=[]
            for _,_,row in sorted(buckets[(split,op)],reverse=True):
                # One task per primary source group; cross-split isolation follows the frozen parent.
                primary=row["group_keys"][0]
                if primary in groups:continue
                groups.add(primary);selection.append(row)
                if len(selection)==cap:break
            if len(selection)!=cap:raise ValueError(f"Not enough candidate groups for {split}/{op}: {len(selection)}")
            selected_for_split[op]=selection
        seen_by_split[split]=selected_for_split
    for op in ("produce","judge","choose","change"):
        a={g for r in seen_by_split["candidate_train"][op] for g in r["group_keys"]}
        b={g for r in seen_by_split["candidate_validation"][op] for g in r["group_keys"]}
        if a&b:raise ValueError(f"group crosses splits: {op}")
    out.mkdir(parents=True)
    files={}
    for split,d in seen_by_split.items():
        for op,rows in d.items():
            path=out/f"{op}_{split}.jsonl"
            with path.open("x",encoding="utf8",newline="\n") as f:
                for row in rows:f.write(compact(row)+"\n")
            files[path.name]={"sha256":digest(path),"rows":len(rows)}
    m={"experiment_id":cfg["experiment_id"],"config_sha256":digest(CONFIG),"source_manifest_sha256":digest(ROOT/cfg["dataset_manifest"]),
       "generator_sha256":digest(Path(__file__)),"selection":"seeded hash, one record per primary group and operation",
       "files":files,"notes":["Final test was not opened.","Each concrete task is a limited proxy for its operation family.",
       "Choose/Judge/Change references are deterministic synthetic; source Produce references are unreviewed.",
       "Parent/child group isolation inherits the underlying data version and does not prove absence of all near-duplicate or pretraining exposure."]}
    (out/"manifest.json").write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("PILOT_DATA_FROZEN",out,flush=True)


if __name__=="__main__":main()
