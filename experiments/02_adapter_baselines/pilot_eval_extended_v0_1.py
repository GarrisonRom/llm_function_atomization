#!/usr/bin/env python3
"""Evaluate longer outputs and training-only few-shot prompts on validation."""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import safe_code_verifier_v0_10 as safe_code
CONFIG=ROOT/"configs/training/pilot_four_operations_v0_1.json"
DEMONSTRATIONS=[]
RE_LINE=re.compile(r"^\s*(s[1-4])\s*\|\s*(supported|contradicted|insufficient_information)\s*\|\s*([A-F])\.([a-z_]+)\s*\|\s*(null|-?\d+)\s*$",re.I|re.M)
RE_CHOICE=re.compile(r"\b([A-F]|ABSTAIN)\s*\|\s*(eligible|none|unknown)\b",re.I)
GUIDANCE={
 "produce":"Skill procedure: locate the answer in the passage and copy the shortest exact span. The result must occur verbatim in the passage.",
 "judge":"Skill procedure: inspect each statement separately; copy the cited candidate field and value from the table. Missing values are null. Emit the required four lines.",
 "choose":"Skill procedure: check each candidate against all three limits. Resolve missing values and abstention before selecting the lowest-cost eligible option.",
 "change":"Skill procedure: compare the specification with the original code, repair the function and check the public examples. Return only the function.",
}


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def code_text(text):
    match=re.search(r"```(?:python)?\s*\n(.*?)```",text,re.S|re.I)
    return (match.group(1) if match else text).strip()


def judge_parse(text):
    found={}
    for m in RE_LINE.finditer(text):
        item,label,cid,field,value=m.groups()
        found[item.lower()]={"label":label.lower(),"candidate_id":cid.upper(),"field":field.lower(),
                             "observed":None if value.lower()=="null" else int(value)}
    return found


def choose_parse(text):
    m=RE_CHOICE.search(text)
    return (m.group(1).upper(),m.group(2).lower()) if m else None


def infer_choice(case):
    fields=case["fields"];limits=case["limits"];eligible=[];unknown=False
    for c in case["candidates"]:
        a,b,d=c[fields["cost"]],c[fields["minimum"]],c[fields["maximum"]]
        checks=[None if a is None else a<=limits["maximum_cost"],
                None if b is None else b>=limits["minimum_requirement"],
                None if d is None else d<=limits["maximum_requirement"]]
        if False in checks:continue
        if None in checks:unknown=True
        else:eligible.append(c)
    if unknown:return ("ABSTAIN","unknown")
    if not eligible:return ("ABSTAIN","none")
    winner=min(eligible,key=lambda c:(c[fields["cost"]],c["id"]))
    return (winner["id"],"eligible")


def skill_check(row,text):
    op=row["operation"];ctx=row["context"]
    if op=="produce":
        answer=text.strip().strip('"\'')
        return bool(answer) and answer in ctx["passage"],"Output must be an exact nonempty substring of the passage."
    if op=="judge":
        p=judge_parse(text);cases={c["id"]:c for c in ctx["case"]["candidates"]}
        if len(p)!=len(ctx["statements"]):return False,"Four correctly formatted lines are required."
        for statement in ctx["statements"]:
            m=re.fullmatch(r"Candidate ([A-F]) has ([a-z_]+) equal to -?\d+\.",statement["text"])
            item=p.get(statement["item_id"])
            if not m or not item:return False,"Every statement needs a line and evidence."
            cid,field=m.groups()
            if item["candidate_id"]!=cid or item["field"]!=field or item["observed"]!=cases[cid][field]:
                return False,"At least one cited field or value does not match the table."
        return True,"ok"
    if op=="choose":
        parsed=choose_parse(text)
        return parsed==infer_choice(ctx["case"]),"The decision or reason failed a rule check against the input table."
    try:
        results=safe_code.verify(code_text(text),ctx["public_tests"])
        return bool(results["all_passed"]),"The function failed a public input/output check or used an unsupported syntax."
    except Exception:
        return False,"The function failed a public input/output check or used an unsupported syntax."


def evaluate(row,text):
    op=row["operation"];ctx=row["context"];r={}
    if op=="produce":
        answer=text.strip().strip('"\'')
        # Quotation marks are treated symmetrically for model and reference.
        norm=lambda s:" ".join(s.strip().strip('"\'').casefold().split())
        r["strict_success"]=norm(answer)==norm(ctx["answer"])
        r["format_or_public_check"]=bool(answer) and answer in ctx["passage"]
    elif op=="choose":
        p=choose_parse(text);expected=(ctx["decision"],ctx["reason"])
        r["format_or_public_check"]=p is not None
        r["decision_correct"]=p is not None and p[0]==expected[0]
        r["reason_correct"]=p is not None and p[1]==expected[1]
        r["should_abstain"]=expected[0]=="ABSTAIN"
        r["did_abstain"]=p is not None and p[0]=="ABSTAIN"
        r["strict_success"]=p==expected
    elif op=="judge":
        parsed=judge_parse(text);label=0;evidence=0;joint=0
        for expected in ctx["items"]:
            a=parsed.get(expected["item_id"]);ev=expected["evidence"]
            label_ok=bool(a and a["label"]==expected["label"])
            ev_ok=bool(a and a["candidate_id"]==ev["candidate_id"] and a["field"]==ev["field"] and a["observed"]==ev["observed"])
            label+=label_ok;evidence+=ev_ok;joint+=label_ok and ev_ok
        r.update(format_or_public_check=len(parsed)==len(ctx["items"]),label_correct_items=label,evidence_correct_items=evidence,
                 joint_correct_items=joint,total_items=len(ctx["items"]),strict_success=joint==len(ctx["items"]))
    else:
        text=code_text(text)
        for name,tests in (("public",ctx["public_tests"]),("hidden",ctx["hidden_tests"])):
            try:
                result=safe_code.verify(text,tests);r[name+"_passed"]=bool(result["all_passed"])
            except Exception:r[name+"_passed"]=False
        r["format_or_public_check"]=r["public_passed"]
        r["strict_success"]=r["public_passed"] and r["hidden_passed"]
    return r


def response_tokens(tokens,eos):
    values=tokens.tolist()
    if eos in values:return values.index(eos)+1
    return len(values)


def generate(model,tokenizer,jobs,max_new_tokens,batch_size):
    outputs=[None]*len(jobs)
    for start in range(0,len(jobs),batch_size):
        sub=jobs[start:start+batch_size]
        text=[tokenizer.apply_chat_template(x["messages"],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in sub]
        batch=tokenizer(text,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        t0=time.perf_counter();torch.cuda.synchronize()
        with torch.inference_mode():generated=model.generate(**batch,do_sample=False,max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,use_cache=True)
        torch.cuda.synchronize();seconds=time.perf_counter()-t0
        tail=generated[:,batch["input_ids"].shape[1]:]
        decoded=tokenizer.batch_decode(tail,skip_special_tokens=True)
        for i,(job,response) in enumerate(zip(sub,decoded,strict=True)):
            outputs[start+i]={"text":response.strip(),"input_tokens":int(batch["attention_mask"][i].sum()),
                "output_tokens":response_tokens(tail[i],tokenizer.eos_token_id),"batch_wall_seconds":seconds,
                "batch_size":len(sub)}
    return outputs


def do_condition(model,tokenizer,rows,op,condition,cfg,dest):
    use_skill=condition in ("base_skill","sft_skill")
    use_fewshot=condition in ("fewshot","sft_fewshot")
    jobs=[]
    for row in rows:
        prefix=(GUIDANCE[op]+"\n\n" if use_skill else "")
        if use_fewshot:
            prefix += "Follow these solved examples. For the final task, return only its required output.\n\n"
            for i,example in enumerate(DEMONSTRATIONS,1):
                prefix += f"Example {i} task:\n{example['instruction']}\nExample {i} answer:\n{example['target']}\n\n"
            prefix += "Final task:\n"
        text=prefix+row["instruction"]
        jobs.append({"messages":[{"role":"user","content":text}]})
    wall_start=time.perf_counter()
    first=generate(model,tokenizer,jobs,cfg["max_new_tokens"][op],cfg["eval_batch_size"])
    second_jobs=[];indices=[];checks=[]
    if use_skill:
        for i,(row,output) in enumerate(zip(rows,first,strict=True)):
            passed,feedback=skill_check(row,output["text"]);checks.append(passed)
            if not passed:
                messages=jobs[i]["messages"]+[{"role":"assistant","content":output["text"]},
                    {"role":"user","content":"Check feedback: "+feedback+" Reconsider the task and return the required final output only."}]
                second_jobs.append({"messages":messages});indices.append(i)
    second=generate(model,tokenizer,second_jobs,cfg["max_new_tokens"][op],cfg["eval_batch_size"]) if second_jobs else []
    final=[x["text"] for x in first]
    for i,out in zip(indices,second,strict=True):final[i]=out["text"]
    records=[];totals=collections.Counter();input_tokens=sum(x["input_tokens"] for x in first+second);output_tokens=sum(x["output_tokens"] for x in first+second)
    for i,(row,text) in enumerate(zip(rows,final,strict=True)):
        score=evaluate(row,text)
        totals.update({k:int(v) for k,v in score.items() if isinstance(v,(int,bool))})
        records.append({"sample_id":row["sample_id"],"first_output":first[i]["text"],"final_output":text,
                        "retry_used":i in indices,"score":score})
    elapsed=time.perf_counter()-wall_start;n=len(rows)
    result={"operation":op,"condition":condition,"n":n,"strict_success_count":totals["strict_success"],
        "strict_success_rate":totals["strict_success"]/n,"format_or_public_check_count":totals["format_or_public_check"],
        "format_or_public_check_rate":totals["format_or_public_check"]/n,"input_tokens":input_tokens,"output_tokens":output_tokens,
        "model_generations":len(first)+len(second),"retry_count":len(second),"wall_seconds_batched":elapsed,
        "seed":cfg["seed"],"split":"candidate_validation","data_dependent_tool":use_skill,
        "max_new_tokens":cfg["max_new_tokens"][op],
        "demonstration_ids":[x["sample_id"] for x in DEMONSTRATIONS] if use_fewshot else []}
    if op=="choose":result.update(decision_accuracy=totals["decision_correct"]/n,reason_accuracy=totals["reason_correct"]/n,
                                  should_abstain_count=totals["should_abstain"],did_abstain_count=totals["did_abstain"])
    if op=="judge":result.update(item_label_accuracy=totals["label_correct_items"]/totals["total_items"],
        item_evidence_accuracy=totals["evidence_correct_items"]/totals["total_items"],item_joint_accuracy=totals["joint_correct_items"]/totals["total_items"])
    if op=="change":result.update(public_pass_rate=totals["public_passed"]/n,hidden_pass_rate=totals["hidden_passed"]/n)
    if use_skill:result["initial_skill_check_pass_rate"]=sum(checks)/n
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    with (dest/"predictions.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for item in records:f.write(json.dumps(item,ensure_ascii=False)+"\n")
    print("EVALUATED",op,condition,json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);ap.add_argument("--operation",required=True,choices=["produce","judge","choose","change"])
    ap.add_argument("--conditions",nargs="+",required=True,choices=["base","base_skill","sft","sft_skill","dpo","fewshot","sft_fewshot"]);args=ap.parse_args()
    cfg=json.loads(CONFIG.read_text(encoding="utf8"));out=Path(args.output);out=out if out.is_absolute() else ROOT/out
    data=out/"data";dm=json.loads((data/"manifest.json").read_text(encoding="utf8"));src=data/f"{args.operation}_candidate_validation.jsonl"
    if dm["config_sha256"]!=digest(CONFIG) or digest(src)!=dm["files"][src.name]["sha256"]:raise ValueError("Evaluation data mismatch")
    rows=[json.loads(x) for x in src.open(encoding="utf8")]
    train_src=data/f"{args.operation}_candidate_train.jsonl"
    if digest(train_src)!=dm["files"][train_src.name]["sha256"]:raise ValueError("Demonstration data mismatch")
    train_rows=[json.loads(x) for x in train_src.open(encoding="utf8")]
    if args.operation=="choose":
        # Cover the three output reasons using training rows only.
        for reason in ("eligible","none","unknown"):
            matching=[x for x in train_rows if x["context"]["reason"]==reason]
            if matching:DEMONSTRATIONS.append(matching[0])
    else:
        DEMONSTRATIONS.extend(train_rows[:2])
    if args.operation in ("judge","choose"):
        cfg["max_new_tokens"][args.operation]=384
    for c in args.conditions:
        if (out/"evaluation_extended"/args.operation/c).exists():raise FileExistsError(f"Evaluation already exists: {args.operation}/{c}")
        if c in ("sft","sft_skill","sft_fewshot","dpo"):
            method="sft" if c.startswith("sft") else "dpo"
            result=out/"adapters"/args.operation/method/"result.json"
            if not result.exists() or json.loads(result.read_text())["status"]!="complete":raise ValueError(f"Missing completed adapter: {result}")
    tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg["model"],local_files_only=True,padding_side="left")
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    print("EVAL_LOAD_MODEL",args.operation,args.conditions,flush=True)
    base=AutoModelForCausalLM.from_pretrained(ROOT/cfg["model"],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa")
    base.to("cuda");base.eval()
    active=None;model=base
    for c in args.conditions:
        method="sft" if c.startswith("sft") else "dpo" if c=="dpo" else None
        if active!=method:
            if active is not None:
                base=model.unload();active=None;model=base
            if method is not None:
                model=PeftModel.from_pretrained(base,out/"adapters"/args.operation/method/"adapter",is_trainable=False)
                model.eval();active=method
        do_condition(model,tokenizer,rows,args.operation,c,cfg,out/"evaluation_extended"/args.operation/c)


if __name__=="__main__":main()
