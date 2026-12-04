#!/usr/bin/env python3
"""Check Qwen3 NLFT correct/incorrect branches produce finite gradients."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import pilot_nlft_train_v0_1 as nlft


def main():
    cfg = json.loads(nlft.CONFIG.read_text(encoding="utf8"))
    rows = [json.loads(x) for x in nlft.SOURCE.open(encoding="utf8")]
    selected = [next(x for x in rows if x["correct"]), next(x for x in rows if not x["correct"])]
    tok = AutoTokenizer.from_pretrained(nlft.ROOT / cfg["model"], local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    items = [nlft.make_triplet(tok, row, cfg) for row in selected]
    batch = nlft.pad_triplets(items, tok.pad_token_id, "cuda")
    model = AutoModelForCausalLM.from_pretrained(nlft.ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
        target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM))
    model.eval(); loss, parts = nlft.loss_for_batch(model, batch, items); loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    result = {"loss_finite": bool(torch.isfinite(loss)), "loss": float(loss.detach().cpu()), "parts": parts,
              "grad_finite": all(bool(torch.isfinite(g).all()) for g in gradients),
              "grad_norm_sum": sum(float(g.float().norm().cpu()) for g in gradients),
              "candidates": [{"case_id": x["case_id"], "correct": x["correct"]} for x in selected],
              "notes": ["Only checks finite loss and gradient, not fidelity to official LLaMA implementation."]}
    dest = nlft.OUTPUT / "nlft_loss_check_v0_1.json"
    with dest.open("x", encoding="utf8", newline="\n") as f: f.write(json.dumps(result, indent=2) + "\n")
    print("NLFT_LOSS_CHECK", json.dumps(result))
    if not result["loss_finite"] or not result["grad_finite"] or result["grad_norm_sum"] <= 0:
        raise ValueError("NLFT loss check failed")


if __name__ == "__main__": main()
