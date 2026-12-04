#!/usr/bin/env python3
"""Run one A1 forward/backward/update per operation on CPU, without saving an adapter."""
from __future__ import annotations

import json
import math
import random
import resource
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from train_v0_1 import CONFIG, encode_pair, load_pairs, losses


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    groups = load_pairs(cfg, "candidate_train")
    dest = ROOT / cfg["output_dir"] / "preflight_cpu_v0_1"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite: {dest}")
    dest.mkdir(parents=True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    start = time.perf_counter()
    records = []
    with (dest / "steps.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for operation in cfg["operations"]:
            pair = encode_pair(tokenizer, groups[operation][0], cfg)
            optimizer.zero_grad(set_to_none=True)
            total, sft, auxiliary, scores = losses(model, pair, "A1", cfg["auxiliary_weight"])
            if not torch.isfinite(total):
                raise ValueError(f"Non-finite {operation} loss")
            total.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).cpu())
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"Non-finite or zero {operation} LoRA gradient: {norm}")
            optimizer.step()
            record = {"operation": operation, "pair_id": pair["pair_id"], "sft_loss": float(sft.detach().cpu()),
                "a1_loss": float(auxiliary.detach().cpu()), "total_loss": float(total.detach().cpu()),
                "gradient_norm_before_clip": norm, "scores": {k: float(v.cpu()) for k, v in scores.items()},
                "elapsed_seconds": round(time.perf_counter() - start, 2)}
            records.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print("A1_CPU_STEP", json.dumps(record, ensure_ascii=False), flush=True)
    result = {"status": "complete", "method": "A1", "device": "cpu", "dtype": "bfloat16",
        "threads": 8, "updates": len(records), "samples_per_operation": 1,
        "seconds_excluding_model_loading": time.perf_counter() - start,
        "max_process_resident_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "config_sha256": sha(CONFIG), "script_sha256": sha(Path(__file__)),
        "training_script_sha256": sha(ROOT / "experiments/04_a1_functional_loss/train_v0_1.py"),
        "limitations": ["Four sequential updates are an implementation feasibility check, not a method comparison.",
            "No adapter is saved and no generalization, label quality or GPU performance is established."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_CPU_COMPLETE", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
