#!/usr/bin/env python3
"""Train matched mixed-operation F0/F1/A1 adapters on complete-output pairs."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha

CONFIG = ROOT / "configs/training/a1_pilot_v0_1.json"
ADDENDUM = ROOT / "configs/training/a1_pilot_addendum_v0_1.json"


def load_pairs(cfg, split):
    data_dir = ROOT / cfg["output_dir"] / "data"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf8"))
    if manifest["status"] != "complete" or manifest["config_sha256"] != sha(CONFIG):
        raise ValueError("Data manifest or configuration mismatch")
    groups = {}
    for operation in cfg["operations"]:
        path = data_dir / f"{operation}_{split}.jsonl"
        if manifest["files"][path.name]["sha256"] != sha(path):
            raise ValueError(f"Data hash mismatch: {path}")
        with path.open(encoding="utf8") as handle:
            rows = [json.loads(line) for line in handle]
        if not rows or any(row["operation"] != operation or row["split"] != split for row in rows):
            raise ValueError(f"Invalid operation or split: {path}")
        groups[operation] = rows
    return groups


def encode_pair(tokenizer, pair, cfg):
    prompts, targets = [], []
    for view in pair["views"]:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": view["instruction"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer.encode(chat, add_special_tokens=False)
        target = tokenizer.encode(view["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if (len(prompt) > cfg["max_prompt_tokens"] or len(target) > cfg["max_answer_tokens_including_eos"]
                or len(prompt) + len(target) > cfg["max_total_tokens"]):
            raise ValueError(f"Oversized sample: {pair['pair_id']}")
        prompts.append(prompt)
        targets.append(target)
    if targets[0] == targets[1] or targets[0][-1] != tokenizer.eos_token_id or targets[1][-1] != tokenizer.eos_token_id:
        raise ValueError(f"Invalid or indistinguishable complete candidates: {pair['pair_id']}")
    # Even cross-candidate combinations must respect the input+output length limit.
    if any(len(p) + len(y) > cfg["max_total_tokens"] for p in prompts for y in targets):
        raise ValueError(f"Oversized cross candidate: {pair['pair_id']}")
    return {"pair_id": pair["pair_id"], "operation": pair["operation"], "language": pair["language"],
            "prompts": prompts, "targets": targets}


def sequence_log_probability(model, prompt, target):
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt + target], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    # Only compute the final answer-position logits; one extra position predicts
    # the first answer token and the final unused prediction is discarded.
    output = model(input_ids=input_ids, attention_mask=attention_mask,
                   logits_to_keep=len(target) + 1, use_cache=False)
    logits = output.logits[:, :-1, :]
    if logits.shape[1] != len(target):
        raise ValueError(f"Unexpected logits length: {logits.shape[1]} vs {len(target)}")
    labels = torch.tensor(target, dtype=torch.long, device=device)
    logp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels, reduction="sum")
    if not torch.isfinite(logp):
        raise ValueError("Non-finite sequence log probability")
    return logp


def losses(model, example, method, weight, temperature=10.0, local_weight=1.0, joint_weight=1.0):
    p, y = example["prompts"], example["targets"]
    s00 = sequence_log_probability(model, p[0], y[0])
    s11 = sequence_log_probability(model, p[1], y[1])
    sft = -(s00 / len(y[0]) + s11 / len(y[1])) / 2
    if method == "F0":
        return sft, sft, None, {"s00": s00.detach(), "s11": s11.detach()}
    s01 = sequence_log_probability(model, p[0], y[1])
    s10 = sequence_log_probability(model, p[1], y[0])
    scores = {"s00": s00.detach(), "s01": s01.detach(), "s10": s10.detach(), "s11": s11.detach()}
    if method == "F1":
        auxiliary = (F.softplus(s01 - s00) + F.softplus(s10 - s11)) / 2
    elif method == "A1":
        auxiliary = F.softplus(-(s00 + s11 - s01 - s10))
    elif method in ("F1T", "A1T", "A1G"):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        local = temperature * (F.softplus((s01 - s00) / temperature) + F.softplus((s10 - s11) / temperature)) / 2
        joint = temperature * F.softplus(-(s00 + s11 - s01 - s10) / temperature)
        scores.update(local_scaled_loss=local.detach(), joint_scaled_loss=joint.detach())
        auxiliary = local if method == "F1T" else joint if method == "A1T" else local_weight * local + joint_weight * joint
    else:
        raise ValueError(f"Unknown method {method}")
    return sft + weight * auxiliary, sft, auxiliary, scores


def gradient_diagnostic(sft, auxiliary, params, weight):
    first = torch.autograd.grad(sft, params, retain_graph=True, allow_unused=True)
    second = torch.autograd.grad(weight * auxiliary, params, retain_graph=True, allow_unused=True)
    a2 = b2 = product = 0.0
    for a, b in zip(first, second, strict=True):
        if a is not None:
            a2 += float(a.detach().double().square().sum().cpu())
        if b is not None:
            b2 += float(b.detach().double().square().sum().cpu())
        if a is not None and b is not None:
            product += float((a.detach().double() * b.detach().double()).sum().cpu())
    na, nb = math.sqrt(a2), math.sqrt(b2)
    return {"sft_gradient_norm": na, "weighted_aux_gradient_norm": nb,
            "weighted_aux_to_sft_gradient_norm": nb / na if na > 1e-12 else None,
            "gradient_cosine": product / (na * nb) if na > 1e-12 and nb > 1e-12 else None,
            "scope": "single pair, LoRA parameters, before optimizer update"}


def epoch_order(groups, seed, epoch, operations):
    pools = {}
    for operation in operations:
        pool = list(groups[operation])
        random.Random(f"{seed}|{epoch}|{operation}").shuffle(pool)
        pools[operation] = pool
    if len({len(pool) for pool in pools.values()}) != 1:
        raise ValueError("Mixed pilot requires equal pair counts per operation")
    result = []
    for index in range(len(next(iter(pools.values())))):
        order = list(operations)
        random.Random(f"{seed}|{epoch}|{index}|operation_order").shuffle(order)
        result.extend(pools[op][index] for op in order)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=("F0", "F1", "A1", "F1T", "A1T", "A1G"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    addendum = json.loads(ADDENDUM.read_text(encoding="utf8"))
    if (addendum["base_config_sha256"] != sha(CONFIG) or addendum["data_manifest_sha256"] !=
            sha(ROOT / cfg["output_dir"] / "data/manifest.json") or not addendum["multiply_loss_by_temperature"]):
        raise ValueError("Temperature addendum does not match the frozen data and configuration")
    groups = load_pairs(cfg, "candidate_train")
    destination = ROOT / cfg["output_dir"] / "adapters" / args.method
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    encoded = {op: [encode_pair(tokenizer, row, cfg) for row in rows] for op, rows in groups.items()}
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    destination.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    step = seen_pairs = seen_tokens = 0
    accumulated = []
    diagnostic_next = True
    with (destination / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(cfg["epochs"]):
            order = epoch_order(encoded, cfg["seed"], epoch, cfg["operations"])
            if len(order) % cfg["gradient_accumulation_pairs"]:
                raise ValueError("Epoch is not divisible by gradient accumulation count")
            optimizer.zero_grad(set_to_none=True)
            for index, example in enumerate(order):
                total, sft, auxiliary, scores = losses(model, example, args.method, cfg["auxiliary_weight"],
                    temperature=addendum["temperature"], local_weight=addendum["local_weight"],
                    joint_weight=addendum["joint_weight"])
                if not torch.isfinite(total):
                    raise ValueError(f"Non-finite loss: {epoch}/{index}/{example['pair_id']}")
                diagnostic = None
                if auxiliary is not None and diagnostic_next:
                    diagnostic = gradient_diagnostic(sft, auxiliary, params, cfg["auxiliary_weight"])
                    diagnostic_next = False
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
                        raise ValueError(f"Non-finite parameter gradient at step {step}")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    entry = {"epoch": epoch + 1, "step": step, "pairs_seen": seen_pairs,
                        "gradient_norm_before_clip": grad_norm, "examples": accumulated,
                        "elapsed_seconds": round(time.perf_counter() - start, 3)}
                    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log.flush()
                    if step == 1 or step % 16 == 0:
                        print("A1_TRAIN", args.method, json.dumps({"step": step, "pairs": seen_pairs,
                            "seconds": entry["elapsed_seconds"], "sft": sum(x["sft"] for x in accumulated) / len(accumulated)}), flush=True)
                    accumulated = []
                    diagnostic_next = step % cfg["diagnostic_every_steps"] == 0
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    model.save_pretrained(destination / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": args.method, "base_model": cfg["base_model"],
        "seed": cfg["seed"], "epochs": cfg["epochs"], "optimizer_steps": step, "pair_exposures": seen_pairs,
        "train_pairs": sum(len(r) for r in encoded.values()), "forward_input_tokens_including_repetition": seen_tokens,
        "training_seconds_excluding_model_load_and_save": elapsed, "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "trainable_parameters": sum(p.numel() for p in params), "gpu": torch.cuda.get_device_name(0),
        "config_sha256": sha(CONFIG), "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "loss_addendum_sha256": sha(ADDENDUM),
        "train_script_sha256": sha(Path(__file__)), "torch": torch.__version__, "dtype": "bfloat16",
        "notes": cfg["limitations"] + ["LoRA dropout is zero for all matched methods; one mixed adapter per method."]}
    (destination / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_TRAIN_COMPLETE", json.dumps({"method": args.method, "steps": step, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
