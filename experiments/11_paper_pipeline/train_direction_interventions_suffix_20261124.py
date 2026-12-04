#!/usr/bin/env python3
"""Common-start FP32 SFT interventions computing only the target-token logit suffix."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from train_sft_baselines import atomic, checkpoint, digest, flat, make_plan
from capture_token_gradients_fp32_v0_2 import assign

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    sft_config_path = ROOT / cfg["sft_config"]
    scfg = json.loads(sft_config_path.read_text(encoding="utf-8"))
    data, sft = ROOT / cfg["data_directory"], ROOT / cfg["sft_directory"]
    capture, directory = ROOT / cfg["capture_directory"], ROOT / cfg["direction_directory"]
    result = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    capture_provenance = json.loads((capture / "provenance.json").read_text(encoding="utf-8"))
    if (result.get("status") != "complete" or
            digest(directory / "directions.npz") != result["directions_sha256"] or
            digest(directory / "summary.json") != result["summary_sha256"] or
            digest(capture / "provenance.json") != result["capture_provenance_sha256"] or
            digest(sft / "parameter_coordinates.json") != result["coordinate_sha256"] or
            capture_provenance["base_dtype"] != "float32"):
        raise ValueError("directions, coordinates or FP32 capture provenance changed")
    warm = sft / "warm" / "final"
    if (digest(warm / "adapter" / "adapter_model.safetensors") != capture_provenance["warm_adapter_sha256"] or
            digest(warm / "training_state.pt") != capture_provenance["warm_optimizer_state_sha256"]):
        raise ValueError("starting warm adapter or optimizer changed")
    if cfg["gpu_max_memory_fraction"] > 0.45 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource contract exceeded")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU memory")
    if not 0.0 <= cfg["eta"] <= 1.0:
        raise ValueError("invalid direction mixing coefficient")
    phases, data_provenance = make_plan(scfg, data)
    original_plan = json.loads((sft / "training_plan.json").read_text(encoding="utf-8"))
    selection_path = capture.parent / "plan/private_selection.jsonl"
    if digest(selection_path) != capture_provenance["selection_sha256"]:
        raise ValueError("capture selection changed")
    direction_groups = {r["material_group_id"] for r in
                        (json.loads(line) for line in selection_path.open(encoding="utf-8"))
                        if r["partition"] == "gradient_discovery"}
    if direction_groups.intersection(r["material_group_id"] for rows in phases.values() for r in rows):
        raise ValueError("identified material group overlaps direction and SFT training selections")
    for op in cfg["operations"]:
        if ([r["sample_id"] for r in phases[op]] != [r["sample_id"] for r in original_plan["phases"][op]]):
            raise ValueError("reconstructed SFT training selection changed")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(2)
        torch.manual_seed(scfg["seed"])
        torch.cuda.manual_seed_all(scfg["seed"])
        model = AutoModelForCausalLM.from_pretrained(ROOT / scfg["model"], local_files_only=True,
                    torch_dtype=torch.float32, attn_implementation="sdpa").to("cuda")
        model.config.use_cache = False
        if float(getattr(model.config, "attention_dropout", 0.0)) != 0.0:
            raise ValueError("unexpected attention dropout")
        model = get_peft_model(model, LoraConfig(r=scfg["lora_r"], lora_alpha=scfg["lora_alpha"],
                    lora_dropout=scfg["lora_dropout"], target_modules=scfg["lora_target_modules"],
                    layers_to_transform=scfg["lora_layers"], bias="none", task_type=TaskType.CAUSAL_LM))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        incompatible = set_peft_model_state_dict(model, load_file(str(warm / "adapter" / "adapter_model.safetensors")),
                                                 adapter_name="default")
        if incompatible.unexpected_keys:
            raise ValueError("warm adapter incompatible")
        coords = json.loads((sft / "parameter_coordinates.json").read_text(encoding="utf-8"))
        named = [(name, par) for name, par in model.named_parameters() if par.requires_grad]
        if [name for name, _ in named] != [entry["name"] for entry in coords["coordinates"]]:
            raise ValueError("trainable parameter coordinate order changed")
        params = [par for _, par in named]
        if any(par.dtype != torch.float32 or list(par.shape) != entry["shape"]
               for par, entry in zip(params, coords["coordinates"], strict=True)):
            raise ValueError("trainable parameter shape or dtype changed")
        reference = np.load(sft / "warm" / "final_parameters.npy", allow_pickle=False)
        if not np.array_equal(reference, flat(params).cpu().numpy()):
            raise ValueError("warm adapter differs from stored vector")
        common = torch.as_tensor(reference, dtype=torch.float32, device="cuda").clone()
        saved_optimizer = torch.load(warm / "training_state.pt", map_location="cpu", weights_only=False)["optimizer"]
        optimizer = torch.optim.AdamW(params, lr=scfg["learning_rate"], betas=tuple(scfg["adam_betas"]),
                                      eps=scfg["adam_epsilon"], weight_decay=scfg["weight_decay"])
        with np.load(directory / "directions.npz", allow_pickle=False) as d:
            directions = {k: torch.as_tensor(d[k].copy(), dtype=torch.float32, device="cuda") for k in d.files}
        for name, direction in directions.items():
            if direction.shape != common.shape or not bool(torch.isfinite(direction).all()) or abs(float(
                    torch.linalg.vector_norm(direction)) - 1) > 1e-5:
                raise ValueError("direction coordinate or norm mismatch: " + name)
        atomic(out / "training_contract.json", {"status": "frozen_before_training",
            "conditions": cfg["conditions"], "operations": cfg["operations"], "eta": cfg["eta"],
            "direction_manifest_sha256": digest(directory / "manifest.json"),
            "capture_provenance_sha256": digest(capture / "provenance.json"),
            "warm_optimizer_sha256": digest(warm / "training_state.pt"),
            "sft_training_plan_sha256": digest(sft / "training_plan.json"),
            "config_sha256": digest(config_path), "sft_config_sha256": digest(sft_config_path),
            "script_sha256": digest(Path(__file__)), "data_provenance": data_provenance,
            "precision": "float32 base and LoRA; TF32 disabled",
            "note": cfg["note"]})
        completed = []
        for op in cfg["operations"]:
            rows = phases[op]
            for condition in cfg["conditions"]:
                assign(params, common)
                optimizer.load_state_dict(copy.deepcopy(saved_optimizer))
                torch.manual_seed(scfg["seed"])
                torch.cuda.manual_seed_all(scfg["seed"])
                arm = out / op / condition
                arm.mkdir(parents=True, exist_ok=False)
                (arm / "updates").mkdir()
                if condition == "ordinary":
                    direction, direction_name = None, None
                else:
                    direction_op = cfg["other_function_map"][op] if condition == "other_function" else op
                    direction_mode = "joint" if condition == "other_function" else condition
                    direction_name = direction_op + "_" + direction_mode
                    direction = directions[direction_name]
                fallback_count, steps = 0, 0
                with (arm / "train_log.jsonl").open("x", encoding="utf-8", newline="\n") as log:
                    for start in range(0, len(rows), scfg["batch_size"]):
                        if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                            raise RuntimeError("disk reserve reached")
                        batch = rows[start:start + scfg["batch_size"]]
                        targets = sum(len(r["tokenized"]["input_ids"]) - r["tokenized"]["prompt_length"] for r in batch)
                        if not targets:
                            raise ValueError("empty target batch")
                        optimizer.zero_grad(set_to_none=True)
                        total_loss = 0.0
                        for row in batch:
                            enc = row["tokenized"]
                            ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device="cuda")
                            prompt = enc["prompt_length"]
                            # The transformer still processes the complete prompt and target.
                            # Only project hidden states at target prediction positions to the
                            # vocabulary, plus the last unused position; this saves memory.
                            target_count = len(enc["input_ids"]) - prompt
                            if prompt < 1 or target_count < 1:
                                raise ValueError("invalid prompt or target length")
                            output = model(input_ids=ids, use_cache=False, logits_to_keep=target_count + 1)
                            if output.logits.shape[1] != target_count + 1:
                                raise ValueError("model did not return the expected logit suffix")
                            logits = output.logits[0, :-1, :].float()
                            loss = F.cross_entropy(logits, ids[0, prompt:], reduction="sum")
                            if not bool(torch.isfinite(loss)):
                                raise ValueError("nonfinite SFT loss")
                            total_loss += float(loss.detach())
                            (loss / targets).backward()
                            del ids, output, logits, loss
                        preclip = flat(params, gradients=True)
                        if not bool(torch.isfinite(preclip).all()):
                            raise ValueError("nonfinite gradient")
                        before = flat(params)
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, scfg["clip_norm"], error_if_nonfinite=True))
                        postclip = flat(params, gradients=True)
                        optimizer.step()
                        adam_update = flat(params) - before
                        adam_norm = float(torch.linalg.vector_norm(adam_update))
                        fallback = None
                        cosine = None
                        if direction is not None and adam_norm > 0:
                            unit = adam_update / adam_norm
                            cosine = float(torch.dot(unit, direction))
                            mixed = (1.0 - cfg["eta"]) * unit + cfg["eta"] * direction
                            mixed_norm = float(torch.linalg.vector_norm(mixed))
                            if not math.isfinite(mixed_norm) or mixed_norm == 0:
                                fallback = "invalid_mixed_direction"
                                fallback_count += 1
                            else:
                                assign(params, before + adam_norm * mixed / mixed_norm)
                        elif direction is not None:
                            fallback = "zero_adam_update"
                            fallback_count += 1
                        actual_update = flat(params) - before
                        if not bool(torch.isfinite(actual_update).all()):
                            raise ValueError("nonfinite actual parameter update")
                        steps += 1
                        np.savez_compressed(arm / "updates" / f"step_{steps:05d}.npz",
                            preclip_gradient=preclip.cpu().numpy(), postclip_gradient=postclip.cpu().numpy(),
                            adam_update=adam_update.cpu().numpy(), actual_update=actual_update.cpu().numpy())
                        entry = {"step": steps, "samples_seen": start + len(batch), "batch_size": len(batch),
                            "sample_ids": [r["sample_id"] for r in batch], "target_tokens_including_eos": targets,
                            "mean_token_nll": total_loss / targets, "preclip_gradient_l2": grad_norm,
                            "adam_update_l2": adam_norm, "actual_update_l2": float(torch.linalg.vector_norm(actual_update)),
                            "adam_update_cosine_direction": cosine, "fallback": fallback,
                            "elapsed_seconds": round(time.monotonic() - started, 1)}
                        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        log.flush()
                        atomic(status, {"status": "training", "operation": op, "condition": condition,
                            "step": steps, "total_steps_in_arm": math.ceil(len(rows) / scfg["batch_size"]),
                            "completed_arms": completed, "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                            "disk_free_gib": round(shutil.disk_usage(out).free / 1024**3, 1),
                            "elapsed_seconds": round(time.monotonic() - started, 1),
                            "updated_utc": datetime.now(timezone.utc).isoformat()})
                checkpoint(model, optimizer, arm / "final", steps)
                np.save(arm / "final_parameters.npy", flat(params).cpu().numpy())
                atomic(arm / "result.json", {"status": "complete", "operation": op, "condition": condition,
                    "direction": direction_name, "steps": steps, "answers": len(rows),
                    "fallback_steps": fallback_count, "train_log_sha256": digest(arm / "train_log.jsonl"),
                    "final_adapter_sha256": digest(arm / "final/adapter/adapter_model.safetensors")})
                completed.append(op + "/" + condition)
        atomic(out / "manifest.json", {"status": "complete", "completed_arms": completed,
            "training_contract_sha256": digest(out / "training_contract.json"),
            "results_sha256": {name: digest(out / name / "result.json") for name in completed},
            "script_sha256": digest(Path(__file__)), "config_sha256": digest(config_path),
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        atomic(status, {"status": "complete", "completed_arms": completed,
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
