#!/usr/bin/env python3
"""Train one mixed-operation LoRA on the union of the four frozen SFT views."""
from __future__ import annotations

import collections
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
OPS = ("produce", "judge", "choose", "change")


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    data = OUTPUT / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    if manifest["config_sha256"] != common.digest(CONFIG):
        raise ValueError("Configuration hash mismatch")
    destination = OUTPUT / "adapters/mixed/sft"
    if destination.exists():
        raise FileExistsError(destination)
    rows, sources, sample_ids = [], {}, set()
    for operation in OPS:
        source = data / f"{operation}_candidate_train.jsonl"
        if manifest["files"][source.name]["sha256"] != common.digest(source):
            raise ValueError(f"Source hash mismatch: {source}")
        records = [json.loads(line) for line in source.open(encoding="utf8")]
        if not records or any(row["operation"] != operation for row in records):
            raise ValueError(f"Unexpected operations in {source}")
        for row in records:
            if row["sample_id"] in sample_ids:
                raise ValueError(f"Duplicate mixed sample: {row['sample_id']}")
            sample_ids.add(row["sample_id"])
        rows.extend(records)
        sources[operation] = {"examples": len(records), "sha256": common.digest(source)}
    seed = cfg["seed"]
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = [common.tokenized(tokenizer, row, row["target"], cfg) for row in rows]
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    destination.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter(); step = seen = tokens = 0; losses = []
    with (destination / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(cfg["train_epochs"]):
            order = list(range(len(encoded))); random.Random(seed + epoch).shuffle(order)
            window = cfg["micro_batch_size"] * 32
            order = [i for j in range(0, len(order), window)
                     for i in sorted(order[j:j + window], key=lambda x: len(encoded[x]["input_ids"]))]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(order), cfg["micro_batch_size"]):
                part = [encoded[i] for i in order[offset:offset + cfg["micro_batch_size"]]]
                batch = common.batch_pad(part, tokenizer.pad_token_id, "cuda")
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite loss at {epoch}:{offset}")
                (loss / cfg["gradient_accumulation_steps"]).backward()
                seen += len(part); tokens += int(batch["attention_mask"].sum()); losses.append(float(loss.detach().cpu()))
                index = offset // cfg["micro_batch_size"] + 1
                if index % cfg["gradient_accumulation_steps"] == 0 or offset + cfg["micro_batch_size"] >= len(order):
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    entry = {"epoch": epoch + 1, "optimizer_step": step, "examples_seen": seen,
                             "loss": losses[-1], "elapsed_seconds": round(time.perf_counter() - started, 2)}
                    log.write(json.dumps(entry) + "\n"); log.flush()
                    if step == 1 or step % 100 == 0:
                        print("MIXED_SFT_STEP", json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - started
    model.save_pretrained(destination / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": "mixed_lora_sft", "examples": len(rows), "sources": sources,
              "operation_counts": dict(collections.Counter(row["operation"] for row in rows)),
              "epochs": cfg["train_epochs"], "example_exposures": seen, "optimizer_steps": step, "seed": seed,
              "processed_nonpadding_tokens": tokens, "mean_microbatch_loss": sum(losses) / len(losses),
              "training_seconds_excluding_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "data_manifest_sha256": common.digest(data / "manifest.json"), "config_sha256": common.digest(CONFIG),
              "script_sha256": common.digest(Path(__file__)), "lora_targets": ["q_proj", "v_proj"],
              "limitations": ["Same source samples and epoch count as all four specialist SFT adapters together, but different training order and shared parameter capacity.",
                              "One seed and no matched random-group or domain-group adapter control.",
                              "Source labels and explanations are not independently human reviewed."]}
    (destination / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("MIXED_SFT_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
