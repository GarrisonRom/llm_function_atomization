#!/usr/bin/env python3
"""Train one LoRA on one frozen operation's scaled train view."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as common

CONFIG = ROOT / "configs/training/scale_four_operations_v0_1.json"
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    data = OUTPUT / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    source = data / f"{args.operation}_candidate_train.jsonl"
    if manifest["config_sha256"] != common.digest(CONFIG) or manifest["files"][source.name]["sha256"] != common.digest(source):
        raise ValueError("Training data or configuration hash mismatch")
    dest = OUTPUT / "adapters" / args.operation / "sft"
    if dest.exists(): raise FileExistsError(dest)
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    if not rows or any(x["operation"] != args.operation for x in rows): raise ValueError("Invalid operation rows")
    seed = cfg["seed"]
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    encoded = [common.tokenized(tokenizer, r, r["target"], cfg) for r in rows]
    print("SCALE_SFT_LOAD", args.operation, len(encoded), flush=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter(); step = seen = tokens = 0; losses = []
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(cfg["train_epochs"]):
            order = list(range(len(encoded)))
            random.Random(seed + epoch).shuffle(order)
            # Sort only small randomized windows to reduce padding without a global curriculum.
            window = cfg["micro_batch_size"] * 32
            order = [i for j in range(0, len(order), window)
                     for i in sorted(order[j:j + window], key=lambda x: len(encoded[x]["input_ids"]))]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(order), cfg["micro_batch_size"]):
                part = [encoded[i] for i in order[offset:offset + cfg["micro_batch_size"]]]
                batch = common.batch_pad(part, tokenizer.pad_token_id, "cuda")
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss): raise ValueError(f"Non-finite loss at epoch={epoch}, offset={offset}")
                (loss / cfg["gradient_accumulation_steps"]).backward()
                seen += len(part); tokens += int(batch["attention_mask"].sum()); value = float(loss.detach().cpu()); losses.append(value)
                batch_index = offset // cfg["micro_batch_size"] + 1
                if batch_index % cfg["gradient_accumulation_steps"] == 0 or offset + cfg["micro_batch_size"] >= len(order):
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    entry = {"epoch": epoch + 1, "optimizer_step": step, "examples_seen": seen, "loss": value,
                             "elapsed_seconds": round(time.perf_counter() - started, 2)}
                    log.write(json.dumps(entry) + "\n"); log.flush()
                    if step == 1 or step % 50 == 0: print("SCALE_SFT_STEP", args.operation, json.dumps(entry), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "operation": args.operation, "method": "lora_sft", "model": cfg["model"],
        "examples": len(rows), "epochs": cfg["train_epochs"], "example_exposures": seen, "optimizer_steps": step,
        "seed": seed, "processed_nonpadding_tokens": tokens, "mean_microbatch_loss": sum(losses) / len(losses),
        "training_seconds_excluding_loading_and_save": seconds, "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "train_data_sha256": common.digest(source), "data_manifest_sha256": common.digest(data / "manifest.json"),
        "config_sha256": common.digest(CONFIG), "script_sha256": common.digest(Path(__file__)),
        "lora_targets": ["q_proj", "v_proj"], "gpu": torch.cuda.get_device_name(0),
        "notes": ["Training labels are candidate source labels or synthetic rules, not independently human reviewed.",
                  "Final independent test was not opened."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_SFT_COMPLETE", args.operation, json.dumps(result), flush=True)


if __name__ == "__main__": main()
