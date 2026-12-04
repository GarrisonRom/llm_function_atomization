#!/usr/bin/env python3
"""Exercise the matched losses on the longest audited training pair before the queue."""
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from scaled_common_v0_1 import CONFIG, config, load_scaled
from train_v0_1 import encode_pair, gradient_diagnostic, losses


def main():
    cfg = config()
    out = ROOT / cfg["output_dir"]
    dest = out / "gpu_preflight.json"
    if dest.exists():
        raise FileExistsError(dest)
    preflight = json.loads((out / "preflight.json").read_text(encoding="utf8"))
    groups, _, metadata = load_scaled(cfg, "candidate_train")
    if preflight.get("status") != "complete" or preflight.get("config_sha256") != sha(CONFIG) or preflight["train"] != metadata:
        raise ValueError("Missing or stale CPU preflight")
    seed = cfg["seeds"][0]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    encoded = [encode_pair(tokenizer, row, cfg) for op in cfg["operations"] for row in groups[op]]
    example = max(encoded, key=lambda row: max(len(p) + len(t) for p in row["prompts"] for t in row["targets"]))
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    results = {}
    for method in cfg["methods"]:
        model.zero_grad(set_to_none=True)
        total, sft, aux, _ = losses(model, example, method, cfg["auxiliary_weight"],
            temperature=cfg["temperature"], local_weight=cfg["local_weight"], joint_weight=cfg["joint_weight"])
        diag = gradient_diagnostic(sft, aux, params, cfg["auxiliary_weight"]) if method == "A1G" else None
        total.backward()
        if not torch.isfinite(total) or any(not torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            raise ValueError(f"Non-finite loss or gradient: {method}")
        results[method] = {"total_loss": float(total.detach().cpu()),
                           "auxiliary_loss": None if aux is None else float(aux.detach().cpu()),
                           "gradient_diagnostic": diag}
        print("A1_SCALED_GPU_PREFLIGHT_METHOD", method, flush=True)
    torch.cuda.synchronize()
    result = {"status": "complete", "config_sha256": sha(CONFIG), "train_manifest_sha256": metadata["dataset_manifest_sha256"],
        "pair_id": example["pair_id"], "operation": example["operation"],
        "max_cross_input_tokens": max(len(p) + len(t) for p in example["prompts"] for t in example["targets"]),
        "methods": results, "seconds": time.perf_counter() - started,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "limitations": ["Single worst-length training pair; this is not an efficacy or complete memory guarantee."]}
    with dest.open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("A1_SCALED_GPU_PREFLIGHT_COMPLETE", json.dumps({"operation": result["operation"],
        "max_cross_input_tokens": result["max_cross_input_tokens"], "gpu_gib": result["max_allocated_gpu_gib"]}), flush=True)


if __name__ == "__main__":
    main()
