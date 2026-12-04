#!/usr/bin/env python3
"""Train a same-data SFT comparator for the AI-feedback NLFT pilot."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import pilot_train_v0_1 as common

OUTPUT = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
SOURCE = OUTPUT / "nlft_examples_v0_1.jsonl"
CONFIG = common.CONFIG


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    dest = OUTPUT / "adapters/sft_ai"
    if dest.exists():
        raise FileExistsError(dest)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    records = [json.loads(line) for line in SOURCE.open(encoding="utf8")]
    rows = [{"sample_id": x["case_id"] + ":" + x["candidate"],
             "instruction": x["instruction"], "target": x["standard_answer"]} for x in records]
    dest.mkdir(parents=True)
    random.seed(cfg["seed"] + 2); torch.manual_seed(cfg["seed"] + 2); torch.cuda.manual_seed_all(cfg["seed"] + 2)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    token_rows = [common.tokenized(tokenizer, row, row["target"], cfg) for row in rows]
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=["q_proj", "v_proj"], bias="none",
        task_type=TaskType.CAUSAL_LM))
    model.train(); optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    log_path = dest / "train_log.jsonl"; log = log_path.open("x", encoding="utf8", newline="\n")
    random_order = random.Random(cfg["seed"] + 2); start = time.perf_counter(); step = seen = 0; loss_sum = 0.0; batches = 0; tokens = 0
    for epoch in range(cfg["train_epochs"]):
        order = list(range(len(token_rows))); random_order.shuffle(order); optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(order), cfg["micro_batch_size"]):
            examples = [token_rows[i] for i in order[offset:offset + cfg["micro_batch_size"]]]
            batch = common.batch_pad(examples, tokenizer.pad_token_id, "cuda")
            loss = model(**batch, use_cache=False).loss
            (loss / cfg["gradient_accumulation_steps"]).backward(); value = float(loss.detach().cpu())
            seen += len(examples); loss_sum += value; batches += 1; tokens += int(batch["attention_mask"].sum())
            if ((offset // cfg["micro_batch_size"] + 1) % cfg["gradient_accumulation_steps"] == 0
                    or offset + cfg["micro_batch_size"] >= len(order)):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                item = {"epoch": epoch + 1, "step": step, "examples_seen": seen, "loss": value}
                log.write(json.dumps(item) + "\n"); log.flush()
                if step == 1 or step % 8 == 0: print("AI_SFT_TRAIN", json.dumps(item), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True); log.close()
    result = {"status": "complete", "method": "sft_ai", "operation": "choose", "examples": len(rows),
              "epochs": cfg["train_epochs"], "optimizer_steps": step, "example_exposures": seen,
              "processed_tokens": tokens, "mean_microbatch_loss": loss_sum / batches,
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "source_feedback_sha256": digest(SOURCE), "config_sha256": digest(CONFIG),
              "notes": ["Same 54 AI-feedback records, with their standard answer as SFT target.",
                        "AI labels are not human feedback; this is a resource-matched exploratory comparator."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("AI_SFT_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__": main()
