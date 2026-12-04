#!/usr/bin/env python3
"""Continue a specialist SFT LoRA with matched chosen-SFT or DPO."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_train_v0_1 as common

LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2"
OUTPUT = ROOT / "outputs/experiments/continued_dpo_from_sft_v0_1"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/continued_dpo_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")
METHODS = ("continued_pair_sft", "continued_pair_dpo")
MICRO_BATCH = 2
ACCUMULATION = 4
EPOCHS = 1
BETA = 0.1
LEARNING_RATE = 1e-5


def dpo_loss(policy_logps, reference_logps, beta=BETA):
    """The first half are chosen, and the second half are rejected."""
    if policy_logps.ndim != 1 or policy_logps.shape != reference_logps.shape or policy_logps.numel() % 2:
        raise ValueError("Expected matching, evenly paired sequence log probabilities")
    if not policy_logps.numel() or beta <= 0:
        raise ValueError("DPO requires at least one pair and a positive beta")
    half = policy_logps.numel() // 2
    margin = ((policy_logps[:half] - policy_logps[half:]) -
              (reference_logps[:half] - reference_logps[half:]))
    return -F.logsigmoid(beta * margin).mean(), margin


def frozen_inputs(operation):
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    data = LARGER / "data/manifest.json"
    pairs_manifest = LARGER / "pair_data/manifest.json"
    preflight = LARGER / "pair_data/tokenization_preflight_v0_1.json"
    source = LARGER / "pair_data" / f"{operation}_train.jsonl"
    start = LARGER / "adapters" / operation / "sft"
    training = LARGER / "data" / f"{operation}_candidate_train.jsonl"
    data_info = json.loads(data.read_text(encoding="utf8"))
    pair_info = json.loads(pairs_manifest.read_text(encoding="utf8"))
    checked = json.loads(preflight.read_text(encoding="utf8"))
    initial = json.loads((start / "result.json").read_text(encoding="utf8"))
    if data_info.get("status") != "complete" or pair_info.get("status") != "complete":
        raise ValueError("Training or pair manifest is incomplete")
    if (data_info["config_sha256"] != common.digest(CONFIG) or
            pair_info["source_manifest_sha256"] != common.digest(data) or
            pair_info["files"][source.name]["sha256"] != common.digest(source)):
        raise ValueError("Frozen config, data or pair hash mismatch")
    if (checked.get("status") != "complete" or not checked.get("passed") or
            checked["pair_manifest_sha256"] != common.digest(pairs_manifest) or
            checked["operations"][operation]["pair_sha256"] != common.digest(source)):
        raise ValueError("Pair tokenization preflight is missing, failed or stale")
    if (initial.get("status") != "complete" or initial.get("operation") != operation or
            initial.get("config_sha256") != common.digest(CONFIG) or
            initial.get("train_data_sha256") != common.digest(training)):
        raise ValueError("Starting specialist SFT does not match the frozen training data")
    adapter = start / "adapter"
    if not (adapter / "adapter_model.safetensors").is_file() or not (adapter / "adapter_config.json").is_file():
        raise ValueError("Starting adapter files are missing")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    if len(rows) != 4000 or len({row["sample_id"] for row in rows}) != 4000:
        raise ValueError("Expected 4000 uniquely identified frozen pairs")
    if any(row.get("operation") != operation for row in rows):
        raise ValueError("A preference pair belongs to another operation")
    return cfg, rows, source, start, adapter


def load_adapter(cfg, adapter, trainable):
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=OPS)
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    dest = OUTPUT / "adapters" / args.operation / args.method
    if dest.exists():
        raise FileExistsError(dest)
    cfg, rows, source, initial, adapter = frozen_inputs(args.operation)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = [{"chosen": common.tokenized(tokenizer, row, row["target"], cfg),
                "rejected": common.tokenized(tokenizer, row, row["rejected"], cfg)} for row in rows]
    seed = cfg["seed"] + 61
    order = list(range(len(encoded)))
    random.Random(seed).shuffle(order)
    window = MICRO_BATCH * 32
    order = [i for start in range(0, len(order), window)
             for i in sorted(order[start:start + window], key=lambda x: max(
                 len(encoded[x]["chosen"]["input_ids"]), len(encoded[x]["rejected"]["input_ids"])))]
    order_hash = hashlib.sha256("\n".join(rows[i]["sample_id"] for i in order).encode("utf8")).hexdigest()

    loading_start = time.perf_counter()
    policy = load_adapter(cfg, adapter, trainable=True)
    reference = load_adapter(cfg, adapter, trainable=False) if args.method == "continued_pair_dpo" else None
    if reference is not None and any(p.requires_grad for p in reference.parameters()):
        raise ValueError("DPO reference has trainable parameters")
    initialization_difference = None
    if reference is not None:
        policy.eval()
        first = [encoded[i] for i in order[:MICRO_BATCH]]
        first_batch = common.batch_pad([x["chosen"] for x in first] + [x["rejected"] for x in first],
                                       tokenizer.pad_token_id, "cuda")
        with torch.inference_mode():
            policy_initial = common.response_logp(policy, first_batch)
            reference_initial = common.response_logp(reference, first_batch)
            initialization_difference = float((policy_initial - reference_initial).abs().max().cpu())
        if not torch.isfinite(policy_initial).all() or not torch.isfinite(reference_initial).all() or initialization_difference > 1e-3:
            raise ValueError(f"Policy/reference initialization mismatch: {initialization_difference}")
        del first_batch, policy_initial, reference_initial
    policy.train()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    parameters = [p for p in policy.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("No trainable policy adapter parameters")
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
    loading_seconds = time.perf_counter() - loading_start
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    step = seen = tokens = 0
    losses = []
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(order), MICRO_BATCH):
            part = [encoded[i] for i in order[offset:offset + MICRO_BATCH]]
            if args.method == "continued_pair_sft":
                batch = common.batch_pad([item["chosen"] for item in part], tokenizer.pad_token_id, "cuda")
                loss = policy(**batch, use_cache=False).loss
                tokens += int(batch["attention_mask"].sum())
            else:
                batch = common.batch_pad([item["chosen"] for item in part] + [item["rejected"] for item in part],
                                         tokenizer.pad_token_id, "cuda")
                with torch.no_grad():
                    reference_logps = common.response_logp(reference, batch)
                policy_logps = common.response_logp(policy, batch)
                loss, _ = dpo_loss(policy_logps, reference_logps)
                tokens += 2 * int(batch["attention_mask"].sum())
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite continuation loss at {offset}")
            (loss / ACCUMULATION).backward()
            seen += len(part)
            value = float(loss.detach().cpu())
            losses.append(value)
            if (offset // MICRO_BATCH + 1) % ACCUMULATION == 0 or offset + MICRO_BATCH >= len(order):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                item = {"optimizer_step": step, "examples_seen": seen, "loss": value,
                        "elapsed_seconds": round(time.perf_counter() - started, 2)}
                log.write(json.dumps(item) + "\n")
                log.flush()
                if step == 1 or step % 50 == 0:
                    print("CONTINUED_PAIR_STEP", args.operation, args.method, json.dumps(item), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    policy.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "operation": args.operation, "method": args.method,
              "examples": len(rows), "epochs": EPOCHS, "example_exposures": seen, "optimizer_steps": step,
              "seed": seed, "micro_batch_size": MICRO_BATCH, "gradient_accumulation_steps": ACCUMULATION,
              "learning_rate": LEARNING_RATE, "dpo_beta": BETA if reference is not None else None,
              "reference": "independent frozen copy of starting specialist SFT" if reference is not None else None,
              "initial_logp_max_abs_difference": initialization_difference,
              "starting_sft_result_sha256": common.digest(initial / "result.json"),
              "starting_adapter_sha256": common.digest(adapter / "adapter_model.safetensors"),
              "starting_adapter_config_sha256": common.digest(adapter / "adapter_config.json"),
              "pair_data_sha256": common.digest(source), "ordered_sample_ids_sha256": order_hash,
              "config_sha256": common.digest(CONFIG), "protocol_sha256": common.digest(PROTOCOL),
              "script_sha256": common.digest(Path(__file__)), "processed_tokens_approx": tokens,
              "loading_seconds": loading_seconds, "training_seconds_excluding_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "mean_microbatch_loss": sum(losses) / len(losses),
              "limitations": ["Source/synthetic candidate preferences are not human preferences.",
                              "Continuations reuse pairs already seen in the full-data SFT view.",
                              "Same input order and optimizer steps; information and compute differ."]}
    with (dest / "result.json").open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("CONTINUED_PAIR_COMPLETE", args.operation, args.method, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
