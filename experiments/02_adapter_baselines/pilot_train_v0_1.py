#!/usr/bin/env python3
"""Train one small SFT or DPO LoRA from the same frozen base model."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"configs/training/pilot_four_operations_v0_1.json"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def tokenized(tokenizer,row,answer,cfg):
    chat=tokenizer.apply_chat_template([{"role":"user","content":row["instruction"]}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prompt=tokenizer.encode(chat,add_special_tokens=False)
    response=tokenizer.encode(answer,add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(prompt)>cfg["max_prompt_tokens"] or len(prompt)+len(response)>cfg["max_total_tokens"]:
        raise ValueError(f"Oversized sample, refusing silent truncation: {row['sample_id']} prompt={len(prompt)} response={len(response)}")
    return {"input_ids":prompt+response,"labels":[-100]*len(prompt)+response,"prompt_len":len(prompt)}


def batch_pad(rows,pad_id,device):
    n=max(len(x["input_ids"]) for x in rows)
    ids=[];labels=[];mask=[]
    for r in rows:
        pad=n-len(r["input_ids"])
        ids.append(r["input_ids"]+[pad_id]*pad)
        labels.append(r["labels"]+[-100]*pad)
        mask.append([1]*len(r["input_ids"])+[0]*pad)
    return {"input_ids":torch.tensor(ids,dtype=torch.long,device=device),
            "attention_mask":torch.tensor(mask,dtype=torch.long,device=device),
            "labels":torch.tensor(labels,dtype=torch.long,device=device)}


def response_logp(model,batch):
    labels=batch["labels"][:,1:]
    out=model(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"],use_cache=False)
    logits=out.logits[:,:-1,:].float()
    mask=labels.ne(-100)
    selected=F.log_softmax(logits,dim=-1).gather(-1,labels.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    return (selected*mask).sum(-1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--operation",required=True,choices=["produce","judge","choose","change"])
    ap.add_argument("--method",required=True,choices=["sft","dpo"]);ap.add_argument("--output",required=True)
    args=ap.parse_args();cfg=json.loads(CONFIG.read_text(encoding="utf8"))
    if args.operation=="produce" and args.method=="dpo":raise ValueError("No reviewed preference pairs for Produce")
    out=Path(args.output);out=out if out.is_absolute() else ROOT/out
    data=out/"data"; data_m=json.loads((data/"manifest.json").read_text(encoding="utf8"))
    if data_m["config_sha256"]!=digest(CONFIG):raise ValueError("Data/config mismatch")
    inp=data/f"{args.operation}_candidate_train.jsonl"
    if digest(inp)!=data_m["files"][inp.name]["sha256"]:raise ValueError("Train data hash mismatch")
    dest=out/"adapters"/args.operation/args.method
    if dest.exists():raise FileExistsError(f"Refusing to overwrite {dest}")
    dest.mkdir(parents=True)
    random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"]);torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg["model"],local_files_only=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    data_rows=[json.loads(x) for x in inp.open(encoding="utf8")]
    token_rows=[]
    for row in data_rows:
        item={"chosen":tokenized(tokenizer,row,row["target"],cfg)}
        if args.method=="dpo":
            if not row.get("rejected"):raise ValueError("Missing rejected preference")
            item["rejected"]=tokenized(tokenizer,row,row["rejected"],cfg)
        token_rows.append(item)
    print("LOAD_MODEL",args.operation,args.method,"training_rows",len(token_rows),flush=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT/cfg["model"],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa")
    model.to("cuda");model.config.use_cache=False
    lc=LoraConfig(r=cfg["lora_r"],lora_alpha=cfg["lora_alpha"],lora_dropout=cfg["lora_dropout"],
                  target_modules=["q_proj","v_proj"],bias="none",task_type=TaskType.CAUSAL_LM)
    model=get_peft_model(model,lc);model.train()
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    total=sum(p.numel() for p in model.parameters())
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg["learning_rate"])
    log=(dest/"train_log.jsonl").open("x",encoding="utf8",newline="\n")
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();step=0;example_count=0;tokens=0;loss_sum=0;batch_count=0
    for epoch in range(cfg["train_epochs"]):
        order=list(range(len(token_rows)));random.Random(cfg["seed"]+epoch).shuffle(order)
        optim.zero_grad(set_to_none=True)
        for offset in range(0,len(order),cfg["micro_batch_size"]):
            indices=order[offset:offset+cfg["micro_batch_size"]];examples=[token_rows[i] for i in indices]
            if args.method=="sft":
                batch=batch_pad([x["chosen"] for x in examples],tokenizer.pad_token_id,"cuda")
                loss=model(**batch,use_cache=False).loss
                tokens+=int(batch["attention_mask"].sum())
            else:
                rows=[x["chosen"] for x in examples]+[x["rejected"] for x in examples]
                batch=batch_pad(rows,tokenizer.pad_token_id,"cuda")
                with torch.no_grad(),model.disable_adapter():reference=response_logp(model,batch)
                policy=response_logp(model,batch);n=len(examples)
                margin=(policy[:n]-policy[n:])-(reference[:n]-reference[n:])
                loss=-F.logsigmoid(cfg["dpo_beta"]*margin).mean()
                tokens+=int(batch["attention_mask"].sum())*2
            if not torch.isfinite(loss):raise ValueError(f"Non-finite loss at epoch {epoch} offset {offset}")
            value=float(loss.detach().cpu());(loss/cfg["gradient_accumulation_steps"]).backward()
            example_count+=len(examples);loss_sum+=value;batch_count+=1
            if ((offset//cfg["micro_batch_size"]+1)%cfg["gradient_accumulation_steps"]==0 or
                offset+cfg["micro_batch_size"]>=len(order)):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0)
                optim.step();optim.zero_grad(set_to_none=True);step+=1
                entry={"epoch":epoch+1,"optimizer_step":step,"examples_seen":example_count,"loss":value,
                       "elapsed_seconds":round(time.perf_counter()-start,3)}
                log.write(json.dumps(entry)+"\n");log.flush()
                if step==1 or step%8==0:print("TRAIN",args.operation,args.method,json.dumps(entry),flush=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    model.save_pretrained(dest/"adapter",safe_serialization=True)
    log.close()
    result={"status":"complete","operation":args.operation,"method":args.method,"base_model":cfg["model"],
        "base_model_source_sha256":digest(ROOT/cfg["model"]/"SOURCE.json"),"experiment_config_sha256":digest(CONFIG),
        "data_manifest_sha256":digest(data/"manifest.json"),"train_data_sha256":digest(inp),"generator_sha256":digest(Path(__file__)),
        "examples":len(token_rows),"epochs":cfg["train_epochs"],"example_exposures":example_count,"optimizer_steps":step,
        "processed_nonpadding_tokens_approx":tokens,"mean_microbatch_loss":loss_sum/batch_count,
        "training_seconds_excluding_model_loading_and_save":seconds,"max_allocated_gpu_gib":torch.cuda.max_memory_allocated()/1024**3,
        "trainable_parameters":trainable,"total_parameters":total,"gpu":torch.cuda.get_device_name(0),
        "torch":torch.__version__,"dtype":"bfloat16","lora_targets":["q_proj","v_proj"],
        "notes":["Candidate data are not independently human approved.","Single seed, small feasibility pilot.",
                 "DPO negative responses are artificial deterministic perturbations, not human preferences."]}
    (dest/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("TRAIN_COMPLETE",args.operation,args.method,json.dumps(result),flush=True)


if __name__=="__main__":main()
