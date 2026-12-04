#!/usr/bin/env python3
"""Train matched winner-SFT or DPO LoRA from the same base and pairs."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as common

CONFIG = ROOT / "configs/training/scale_four_operations_v0_1.json"
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
BETA = 0.1
EPOCHS = 1
MICRO_BATCH = 2
ACCUMULATION = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--method", required=True, choices=("pair_sft", "pair_dpo"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    data = OUTPUT / "pair_data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    source = data / f"{args.operation}_train.jsonl"
    if common.digest(source) != manifest["files"][source.name]["sha256"]: raise ValueError("Pair data hash mismatch")
    dest = OUTPUT / "adapters" / args.operation / args.method
    if dest.exists(): raise FileExistsError(dest)
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    seed = cfg["seed"] + 11
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    encoded = [{"chosen": common.tokenized(tokenizer, r, r["target"], cfg),
                "rejected": common.tokenized(tokenizer, r, r["rejected"], cfg)} for r in rows]
    print("PAIR_LOAD", args.operation, args.method, len(rows), flush=True)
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
        for epoch in range(EPOCHS):
            order = list(range(len(encoded))); random.Random(seed + epoch).shuffle(order)
            # Both methods use the same order and sorting key.
            window = MICRO_BATCH * 32
            order = [i for j in range(0, len(order), window)
                     for i in sorted(order[j:j + window], key=lambda x: max(len(encoded[x]["chosen"]["input_ids"]), len(encoded[x]["rejected"]["input_ids"])))]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(order), MICRO_BATCH):
                part = [encoded[i] for i in order[offset:offset + MICRO_BATCH]]
                if args.method == "pair_sft":
                    batch = common.batch_pad([x["chosen"] for x in part], tokenizer.pad_token_id, "cuda")
                    loss = model(**batch, use_cache=False).loss
                    tokens += int(batch["attention_mask"].sum())
                else:
                    both = [x["chosen"] for x in part] + [x["rejected"] for x in part]
                    batch = common.batch_pad(both, tokenizer.pad_token_id, "cuda")
                    with torch.no_grad(), model.disable_adapter():
                        reference = common.response_logp(model, batch)
                    policy = common.response_logp(model, batch); n = len(part)
                    margin = (policy[:n] - policy[n:]) - (reference[:n] - reference[n:])
                    loss = -F.logsigmoid(BETA * margin).mean()
                    tokens += int(batch["attention_mask"].sum()) * 2
                if not torch.isfinite(loss): raise ValueError(f"Non-finite pair loss at {offset}")
                (loss / ACCUMULATION).backward(); seen += len(part); value = float(loss.detach().cpu()); losses.append(value)
                if (offset // MICRO_BATCH + 1) % ACCUMULATION == 0 or offset + MICRO_BATCH >= len(order):
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    entry = {"epoch": epoch + 1, "optimizer_step": step, "examples_seen": seen, "loss": value,
                             "elapsed_seconds": round(time.perf_counter() - started, 2)}
                    log.write(json.dumps(entry) + "\n"); log.flush()
                    if step == 1 or step % 50 == 0: print("PAIR_STEP", args.operation, args.method, json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - started
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": args.method, "operation": args.operation, "examples": len(rows),
        "epochs": EPOCHS, "optimizer_steps": step, "example_exposures": seen, "seed": seed,
        "micro_batch_size": MICRO_BATCH, "gradient_accumulation_steps": ACCUMULATION,
        "dpo_beta": BETA if args.method == "pair_dpo" else None, "learning_rate": cfg["learning_rate"],
        "training_seconds_excluding_loading_and_save": seconds, "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "processed_tokens_approx": tokens, "mean_microbatch_loss": sum(losses) / len(losses),
        "pair_data_sha256": common.digest(source), "config_sha256": common.digest(CONFIG),
        "script_sha256": common.digest(Path(__file__)),
        "notes": ["Same base model, pairs, seed, order and updates for pair_sft and pair_dpo.",
                  "DPO uses the base with adapter disabled as the frozen reference.",
                  "Rejected answers are synthetic/source alternatives; not human preferences.",
                  "Compute and information differ between methods."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("PAIR_COMPLETE", args.operation, args.method, json.dumps(result), flush=True)


if __name__ == "__main__": main()
