#!/usr/bin/env python3
"""Train one matched method/seed on the audited larger paired data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from train_v0_1 import encode_pair, epoch_order, gradient_diagnostic, losses


def fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            digest.update(name.encode("utf8"))
            digest.update(parameter.detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    cfg = config()
    gradient_config_path = ROOT / "configs/training/a1_scaled_gradients_v0_1.json"
    gradient_config = json.loads(gradient_config_path.read_text(encoding="utf8"))
    if (gradient_config.get("experiment_id") != cfg["experiment_id"]
            or gradient_config.get("epoch_index") != 0
            or not isinstance(gradient_config.get("pairs_per_operation"), int)
            or gradient_config["pairs_per_operation"] < 1):
        raise ValueError("Invalid gradient sampling protocol")
    if args.method not in cfg["methods"] or args.seed not in cfg["seeds"]:
        raise ValueError("Method or seed is outside the frozen configuration")
    out = ROOT / cfg["output_dir"]
    preflight = json.loads((out / "preflight.json").read_text(encoding="utf8"))
    groups, _, data = load_scaled(cfg, "candidate_train")
    if preflight.get("status") != "complete" or preflight.get("config_sha256") != sha(CONFIG) or preflight["train"] != data:
        raise ValueError("Missing or stale preflight")
    destination = out / "adapters" / str(args.seed) / args.method
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    encoded = {op: [encode_pair(tokenizer, row, cfg) for row in rows] for op, rows in groups.items()}
    diagnostic_ids = {}
    for op, rows in encoded.items():
        count = gradient_config["pairs_per_operation"]
        if len(rows) < count:
            raise ValueError(f"Not enough {op} pairs for gradient sampling")
        ordered = sorted(rows, key=lambda row: hashlib.sha256(
            f"{gradient_config['selection_seed']}|gradient|{row['pair_id']}".encode()).hexdigest())
        diagnostic_ids[op] = [row["pair_id"] for row in ordered[:count]]
    diagnostic_set = {pair_id for values in diagnostic_ids.values() for pair_id in values}
    if len(diagnostic_set) != sum(map(len, diagnostic_ids.values())):
        raise ValueError("Gradient sample IDs are not unique")
    diagnostic_sha = hashlib.sha256(json.dumps(diagnostic_ids, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode()).hexdigest()
    orders = [epoch_order(encoded, args.seed, epoch, cfg["operations"]) for epoch in range(cfg["epochs"])]
    if any(len(order) % cfg["gradient_accumulation_pairs"] for order in orders):
        raise ValueError("Epoch does not divide gradient accumulation")
    order_sha = hashlib.sha256(json.dumps([[x["pair_id"] for x in order] for order in orders],
                                          ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
    initial_sha = fingerprint(model)
    if args.method != "F0":
        control = json.loads((out / "adapters" / str(args.seed) / "F0/result.json").read_text(encoding="utf8"))
        if (control.get("status") != "complete" or control.get("config_sha256") != sha(CONFIG)
                or control.get("initial_lora_sha256") != initial_sha or control.get("order_sha256") != order_sha
                or control.get("gradient_sample_sha256") != diagnostic_sha
                or control.get("gradient_config_sha256") != sha(gradient_config_path)):
            raise ValueError("SFT control initialization, order or configuration mismatch")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    destination.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    step = seen_pairs = seen_tokens = 0
    accumulated = []
    recorded_diagnostics = set()
    with (destination / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch, order in enumerate(orders):
            optimizer.zero_grad(set_to_none=True)
            for index, example in enumerate(order):
                total, sft, auxiliary, scores = losses(model, example, args.method, cfg["auxiliary_weight"],
                    temperature=cfg["temperature"], local_weight=cfg["local_weight"], joint_weight=cfg["joint_weight"])
                if not torch.isfinite(total):
                    raise ValueError(f"Non-finite loss for {example['pair_id']}")
                diagnostic = None
                if auxiliary is not None and epoch == gradient_config["epoch_index"] and example["pair_id"] in diagnostic_set:
                    diagnostic = gradient_diagnostic(sft, auxiliary, params, cfg["auxiliary_weight"])
                    recorded_diagnostics.add(example["pair_id"])
                (total / cfg["gradient_accumulation_pairs"]).backward()
                accumulated.append({"pair_id": example["pair_id"], "operation": example["operation"],
                    "total": float(total.detach().cpu()), "sft": float(sft.detach().cpu()),
                    "aux": None if auxiliary is None else float(auxiliary.detach().cpu()),
                    "scores": {k: float(v.cpu()) for k, v in scores.items()}, "gradient_diagnostic": diagnostic})
                seen_pairs += 1
                seen_tokens += sum(len(p) + len(y) for p, y in zip(example["prompts"], example["targets"], strict=True))
                if args.method != "F0":
                    seen_tokens += len(example["prompts"][0]) + len(example["targets"][1])
                    seen_tokens += len(example["prompts"][1]) + len(example["targets"][0])
                if (index + 1) % cfg["gradient_accumulation_pairs"] == 0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).cpu())
                    if not math.isfinite(grad_norm):
                        raise ValueError(f"Non-finite gradient at step {step}")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    entry = {"epoch": epoch + 1, "step": step, "pairs_seen": seen_pairs,
                        "gradient_norm_before_clip": grad_norm, "examples": accumulated,
                        "elapsed_seconds": round(time.perf_counter() - start, 3)}
                    log.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()
                    if step == 1 or step % 32 == 0:
                        print("A1_SCALED_TRAIN", args.seed, args.method, json.dumps({"step": step,
                            "pairs": seen_pairs, "seconds": entry["elapsed_seconds"]}), flush=True)
                    accumulated = []
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if step != preflight["optimizer_steps_per_model"] or accumulated:
        raise RuntimeError("Training stopped with an unexpected step count")
    expected_diagnostics = set() if args.method == "F0" else diagnostic_set
    if recorded_diagnostics != expected_diagnostics:
        raise RuntimeError("Gradient sample count does not match the fixed per-operation protocol")
    model.save_pretrained(destination / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": args.method, "base_model": cfg["base_model"], "seed": args.seed,
        "epochs": cfg["epochs"], "optimizer_steps": step, "pair_exposures": seen_pairs,
        "train_pairs": data["rows"], "forward_input_tokens_including_repetition": seen_tokens,
        "initial_lora_sha256": initial_sha, "order_sha256": order_sha,
        "gradient_config_sha256": sha(gradient_config_path), "gradient_sample_sha256": diagnostic_sha,
        "gradient_sample_pair_ids_by_operation": diagnostic_ids,
        "gradient_diagnostic_count": len(recorded_diagnostics),
        "training_seconds_excluding_model_load_and_save": elapsed,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "trainable_parameters": sum(p.numel() for p in params), "gpu": torch.cuda.get_device_name(0),
        "config_sha256": sha(CONFIG), "data_manifest_sha256": data["dataset_manifest_sha256"],
        "train_script_sha256": sha(Path(__file__)), "torch": torch.__version__, "dtype": "bfloat16",
        "limitations": cfg["limitations"]}
    with (destination / "result.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("A1_SCALED_TRAIN_COMPLETE", args.seed, args.method, json.dumps({"steps": step, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
