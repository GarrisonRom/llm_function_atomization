#!/usr/bin/env python3
"""SFT comparator matching the NLFT v2 records, seed and update schedule.

This is a small exploratory comparison. NLFT also consumes generated responses
and critiques, while SFT learns the corresponding reference answer.
"""
from __future__ import annotations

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
import pilot_eval_ai_critiques_v0_2 as evaluation

OUTPUT = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
DATA = ROOT / "outputs/experiments/pilot_four_operations_v0_1/data"
SOURCE = OUTPUT / "nlft_examples_ai_critiques_v0_2.jsonl"
METHOD = "sft_matched_nlft_v1"


def main():
    dest = OUTPUT / "adapters" / METHOD
    eval_dirs = [OUTPUT / "evaluation/choose" / (METHOD + suffix) for suffix in ("", "_skill")]
    for path in [dest, *eval_dirs]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    cfg = json.loads(common.CONFIG.read_text(encoding="utf8"))
    data_manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    validation = DATA / "choose_candidate_validation.jsonl"
    if (data_manifest["config_sha256"] != common.digest(common.CONFIG)
            or data_manifest["files"][validation.name]["sha256"] != common.digest(validation)):
        raise ValueError("Validation data or configuration hash mismatch")
    source = [json.loads(line) for line in SOURCE.open(encoding="utf8")]
    seed = cfg["seed"] + 3
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = [{"sample_id": r["case_id"] + ":" + r["candidate"], "instruction": r["instruction"]}
            for r in source]
    token_rows = [common.tokenized(tokenizer, row, record["standard_answer"], cfg)
                  for row, record in zip(rows, source, strict=True)]
    dest.mkdir(parents=True)
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / cfg["model"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    order_rng = random.Random(seed)
    seen = step = tokens = 0
    losses = []
    start = time.perf_counter()
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(cfg["train_epochs"]):
            order = list(range(len(token_rows)))
            order_rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            for offset, index in enumerate(order):
                batch = common.batch_pad([token_rows[index]], tokenizer.pad_token_id, "cuda")
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite SFT loss at {epoch}:{offset}")
                (loss / 4).backward()
                value = float(loss.detach().cpu())
                losses.append(value)
                seen += 1
                tokens += int(batch["attention_mask"].sum())
                if (offset + 1) % 4 == 0 or offset + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    entry = {"epoch": epoch + 1, "step": step, "examples_seen": seen, "loss": value}
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    if step == 1 or step % 8 == 0:
                        print("MATCHED_SFT_TRAIN", json.dumps(entry), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": METHOD, "operation": "choose",
              "examples": len(rows), "distinct_cases": len({r["case_id"] for r in source}),
              "epochs": cfg["train_epochs"], "optimizer_steps": step, "example_exposures": seen,
              "micro_batch_size": 1, "gradient_accumulation_steps": 4, "seed": seed,
              "processed_tokens": tokens, "mean_microbatch_loss": sum(losses) / len(losses),
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "source_feedback_sha256": common.digest(SOURCE), "config_sha256": common.digest(common.CONFIG),
              "script_sha256": common.digest(Path(__file__)),
              "notes": ["Same records, source ordering, seed, LoRA settings and update schedule as NLFT v2.",
                        "SFT uses the reference answer for each record; NLFT uses the answer, generated response and AI critique.",
                        "Training compute, input tokens and information available differ across methods.",
                        "Single seed and repeatedly examined validation set: exploratory only."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("MATCHED_SFT_COMPLETE", json.dumps(result), flush=True)
    tokenizer.padding_side = "left"
    model.eval()
    validation_rows = [json.loads(line) for line in validation.open(encoding="utf8")]
    for condition, out in zip(("sft_ai", "sft_ai_skill"), eval_dirs, strict=True):
        evaluation.do_condition(model, tokenizer, validation_rows, "choose", condition, cfg, out)
    print("MATCHED_SFT_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
