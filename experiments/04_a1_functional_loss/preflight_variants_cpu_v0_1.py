#!/usr/bin/env python3
"""Check all A1 loss variants with real Qwen LoRA forward/backward on CPU."""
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
from diagnose_cpu_v0_1 import choose_rows
from train_v0_1 import ADDENDUM, CONFIG, encode_pair, load_pairs, losses


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    addendum = json.loads(ADDENDUM.read_text(encoding="utf8"))
    if (addendum["base_config_sha256"] != sha(CONFIG) or addendum["data_manifest_sha256"] !=
            sha(ROOT / cfg["output_dir"] / "data/manifest.json")):
        raise ValueError("Addendum does not match configuration or data")
    groups = load_pairs(cfg, "candidate_train")
    dest = ROOT / cfg["output_dir"] / "preflight_variants_cpu_v0_1"
    if dest.exists():
        raise FileExistsError(dest)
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
    start = time.perf_counter()
    records = []
    with (dest / "steps.jsonl").open("x", encoding="utf8", newline="\n") as handle:
        for operation in cfg["operations"]:
            pair = encode_pair(tokenizer, choose_rows(groups[operation], 1, cfg["seed"])[0], cfg)
            for method in ("F0", "F1", "A1", "F1T", "A1T", "A1G"):
                model.zero_grad(set_to_none=True)
                total, sft, auxiliary, scores = losses(model, pair, method, cfg["auxiliary_weight"],
                    temperature=addendum["temperature"], local_weight=addendum["local_weight"],
                    joint_weight=addendum["joint_weight"])
                if not torch.isfinite(total):
                    raise ValueError(f"Non-finite loss: {operation}/{method}")
                total.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).cpu())
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError(f"Invalid total LoRA gradient: {operation}/{method}")
                record = {"operation": operation, "method": method, "pair_id": pair["pair_id"],
                    "sft_loss": float(sft.detach().cpu()),
                    "auxiliary_loss": None if auxiliary is None else float(auxiliary.detach().cpu()),
                    "total_loss": float(total.detach().cpu()), "total_gradient_norm_before_clip": norm,
                    "scores": {k: float(v.cpu()) for k, v in scores.items()},
                    "elapsed_seconds": round(time.perf_counter() - start, 2)}
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            print("A1_VARIANT_CPU_OPERATION", operation, "methods", 6,
                  "elapsed_seconds", round(time.perf_counter() - start, 1), flush=True)
    result = {"status": "complete", "forward_backward_cases": len(records), "operations": len(cfg["operations"]),
        "methods": ["F0", "F1", "A1", "F1T", "A1T", "A1G"], "one_pair_per_operation": True,
        "optimizer_updates": 0, "device": "cpu", "dtype": "bfloat16",
        "seconds_excluding_model_loading": time.perf_counter() - start,
        "max_process_resident_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "config_sha256": sha(CONFIG), "loss_addendum_sha256": sha(ADDENDUM),
        "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "training_script_sha256": sha(ROOT / "experiments/04_a1_functional_loss/train_v0_1.py"),
        "script_sha256": sha(Path(__file__)), "steps_sha256": sha(dest / "steps.jsonl"),
        "limitations": ["Only checks finite total loss and LoRA gradient for one pair per operation per method.",
            "Does not establish correct learning, GPU reliability or performance benefits."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_VARIANT_CPU_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
