#!/usr/bin/env python3
"""Train the NLFT Qwen port or matched SFT on a synthetic feedback stress test."""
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
import pilot_nlft_train_v0_2 as nlft
import pilot_train_v0_1 as common

CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
OUTPUT = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
EPOCHS = 2
ACCUMULATION = 4
ADAPTATION_CONFIG = None
ADAPTATION_CONFIG_PATH = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--method", required=True, choices=("nlft_auto", "nlft_matched_sft"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    adaptation = ADAPTATION_CONFIG or {}
    training_cfg = adaptation.get("training", {})
    lora_cfg = adaptation.get("lora", {})
    epochs = int(training_cfg.get("epochs", EPOCHS))
    micro_batch_size = int(training_cfg.get("micro_batch_size", 1))
    accumulation = int(training_cfg.get("gradient_accumulation_steps", ACCUMULATION))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
    if micro_batch_size != 1:
        raise ValueError("The pinned NLFT objective currently requires micro_batch_size=1")
    source = OUTPUT / "nlft_data" / args.operation / "examples.jsonl"
    manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
    if common.digest(source) != manifest["examples_sha256"]: raise ValueError("NLFT data hash mismatch")
    dest = OUTPUT / "adapters" / args.operation / args.method
    if dest.exists(): raise FileExistsError(dest)
    records = [json.loads(line) for line in source.open(encoding="utf8")]
    seed = cfg["seed"] + int(training_cfg.get("seed_offset", 23))
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if args.method == "nlft_auto":
        rows = [nlft.make_triplet(tok, row, cfg) for row in records]
    else:
        rows = [common.tokenized(tok, {"sample_id": r["sample_id"], "instruction": r["instruction"]}, r["standard_answer"], cfg)
                for r in records]
    tokens_per_epoch = sum(sum(len(item["triplet"][name]["input_ids"]) for name in ("wrap", "base", "correct"))
                           for item in rows) if args.method == "nlft_auto" else sum(len(item["input_ids"]) for item in rows)
    print("SYNTHETIC_NLFT_LOAD", args.operation, args.method, len(rows), flush=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=int(lora_cfg.get("r", cfg["lora_r"])),
        lora_alpha=int(lora_cfg.get("alpha", cfg["lora_alpha"])),
        lora_dropout=float(lora_cfg.get("dropout", cfg["lora_dropout"])),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        bias=lora_cfg.get("bias", "none"), task_type=TaskType.CAUSAL_LM))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    dest.mkdir(parents=True); torch.cuda.reset_peak_memory_stats()
    order_rng = random.Random(seed); step = seen = 0; losses = []; start = time.perf_counter()
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(epochs):
            order = list(range(len(rows))); order_rng.shuffle(order); optimizer.zero_grad(set_to_none=True)
            for offset, idx in enumerate(order):
                if args.method == "nlft_auto":
                    item = rows[idx]; batch = nlft.pad_triplets([item], tok.pad_token_id, "cuda")
                    loss, parts = nlft.loss_for_batch(model, batch, [item])
                else:
                    batch = common.batch_pad([rows[idx]], tok.pad_token_id, "cuda")
                    loss = model(**batch, use_cache=False).loss; parts = {}
                if not torch.isfinite(loss): raise ValueError(f"Non-finite loss at {epoch}:{offset}")
                (loss / accumulation).backward(); value = float(loss.detach().cpu()); losses.append(value); seen += 1
                if (offset + 1) % accumulation == 0 or offset + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_grad_norm)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    entry = {"epoch": epoch + 1, "step": step, "examples_seen": seen, "loss": value,
                             "elapsed_seconds": round(time.perf_counter() - start, 2), **parts}
                    log.write(json.dumps(entry) + "\n"); log.flush()
                    if step == 1 or step % 32 == 0: print("SCALE_NLFT_STEP", args.operation, args.method, json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    if args.method == "nlft_matched_sft":
        implementation_note = "Matched reference-answer SFT; no NLFT loss is used."
    elif ADAPTATION_CONFIG:
        implementation_note = "Pinned author loss components are applied to Qwen through AutoModel; this is not the unchanged upstream LLaMA training wrapper."
    else:
        implementation_note = "Exploratory Qwen NLFT port from pilot_nlft_train_v0_2; it differs from the pinned author loss."
    result = {"status": "complete", "method": args.method, "operation": args.operation, "examples": len(rows),
        "correct_candidates": manifest["correct"], "epochs": epochs, "optimizer_steps": step, "example_exposures": seen,
        "seed": seed, "micro_batch_size": micro_batch_size, "gradient_accumulation_steps": accumulation,
        "learning_rate": cfg["learning_rate"], "training_seconds_excluding_loading_and_save": seconds,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3, "mean_microbatch_loss": sum(losses) / len(losses), "nonpadding_input_tokens_approx": tokens_per_epoch * epochs,
        "feedback_data_sha256": common.digest(source), "config_sha256": common.digest(CONFIG),
        "adaptation_config_sha256": common.digest(ADAPTATION_CONFIG_PATH) if ADAPTATION_CONFIG_PATH else None,
        "lora_targets": lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        "script_sha256": common.digest(Path(__file__)),
        "official_nlft_commit": nlft.OFFICIAL_COMMIT,
        "notes": [implementation_note,
                  "Candidates are source/reference answers and synthetic negatives checked by rules or source labels; critiques are program templates.",
                  "SFT and NLFT share base, record order, seed and step count; information and compute differ.",
                  "The two response records per input are a post-hoc synthetic stress test, not natural on-policy samples; SFT repeats each reference answer."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_NLFT_COMPLETE", args.operation, args.method, json.dumps(result), flush=True)


if __name__ == "__main__": main()
