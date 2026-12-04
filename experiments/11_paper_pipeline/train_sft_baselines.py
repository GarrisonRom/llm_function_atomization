#!/usr/bin/env python3
"""Shared SFT warm start and four matched, independently initialized experts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def keyhash(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def atomic(path, obj):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def flat(params, gradients=False):
    values = []
    for p in params:
        v = p.grad if gradients else p.detach()
        if v is None:
            if not gradients:
                raise ValueError("missing parameter")
            v = torch.zeros_like(p)
        values.append(v.detach().float().reshape(-1))
    return torch.cat(values)


def choose_stratified(rows, count, seed, phase):
    strata = defaultdict(list)
    for row in rows:
        strata[row["stratum"]].append(row)
    queues = {}
    for key in sorted(strata, key=lambda x: x.encode("utf-8")):
        ordered = sorted(strata[key], key=lambda r: (keyhash(seed, phase, r["sample_id"]),
                                                       r["sample_id"].encode("utf-8")))
        queues[key] = deque(ordered)
    selected = []
    while len(selected) < count and any(queues.values()):
        for key in sorted(queues, key=lambda x: x.encode("utf-8")):
            if queues[key] and len(selected) < count:
                selected.append(queues[key].popleft())
    if len(selected) != count:
        raise ValueError(f"insufficient examples for {phase}: {len(selected)} < {count}")
    return sorted(selected, key=lambda r: (keyhash(seed, phase, "order", r["sample_id"]),
                                            r["sample_id"].encode("utf-8")))


def make_plan(cfg, data):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "exploratory_candidates_not_quality_approved":
        raise ValueError("candidate manifest is incomplete or status differs")
    path = data / "expert_train.jsonl"
    if digest(path) != manifest["outputs"][path.name]["sha256"]:
        raise ValueError("training file digest mismatch")
    by_pool_op = defaultdict(list)
    group_pool, seen = {}, set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sid, group, op = row["sample_id"], row["material_group_id"], row["operation"]
            if sid in seen or row["partition"] != "expert_train" or op not in cfg["operations"]:
                raise ValueError("duplicate or invalid training row")
            seen.add(sid)
            enc = row["tokenized"]
            ids, prompt, alen = enc["input_ids"], enc["prompt_length"], enc["answer_length"]
            if not (0 < prompt < len(ids) and len(ids) == prompt + alen + 1 and
                    enc["eos_in_training"] and not enc["eos_in_span"]):
                raise ValueError("invalid target mask or token accounting")
            bucket = int(keyhash(cfg["selection_seed"], "warm_or_expert", group), 16) % 100
            which = "warm" if bucket < cfg["warm_group_hash_percent"] else "expert"
            if group in group_pool and group_pool[group] != which:
                raise ValueError("a material group crosses training pools")
            group_pool[group] = which
            by_pool_op[(which, op)].append(row)
    phases = {}
    warm = []
    for op in cfg["operations"]:
        warm.extend(choose_stratified(by_pool_op[("warm", op)], cfg["warm_samples_per_operation"],
                                      cfg["selection_seed"], "warm:" + op))
        phases[op] = choose_stratified(by_pool_op[("expert", op)], cfg["expert_samples_per_operation"],
                                        cfg["selection_seed"], "expert:" + op)
    phases["warm"] = sorted(warm, key=lambda r: (keyhash(cfg["selection_seed"], "warm", "order", r["sample_id"]),
                                                   r["sample_id"].encode("utf-8")))
    all_ids = [r["sample_id"] for rows in phases.values() for r in rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("training selections overlap")
    return phases, {"manifest_sha256": digest(data / "manifest.json"), "training_sha256": digest(path),
                    "available_by_pool_and_operation": {"/".join(k): len(v) for k, v in by_pool_op.items()}}


def checkpoint(model, optimizer, path, step):
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path / "adapter", safe_serialization=True)
    torch.save({"step": step, "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
               path / "training_state.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg_path = ROOT / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data, out = ROOT / cfg["data_directory"], ROOT / cfg["output_directory"]
    if out.exists():
        raise FileExistsError("refusing to overwrite " + str(out))
    if cfg["gpu_max_memory_fraction"] > 0.45 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource limits exceed run contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("not enough free GPU memory")
    phases, provenance = make_plan(cfg, data)
    out.mkdir(parents=True)
    status = out / "status.json"
    started = time.monotonic()
    try:
        plan = {"status": "selection_frozen", "config_sha256": digest(cfg_path),
                "script_sha256": digest(Path(__file__)), "provenance": provenance,
                "phases": {name: [{"sample_id": r["sample_id"], "material_group_id": r["material_group_id"],
                                    "operation": r["operation"], "stratum": r["stratum"],
                                    "answer_tokens": r["tokenized"]["answer_length"]} for r in rows]
                           for name, rows in phases.items()},
                "limitations": ["Exploratory unverified candidate references and licenses.",
                                "Four selected Q/V LoRA layers only; no full-model or all-layer gradient claims.",
                                "Single training seed; task quality requires separate independent evaluation."]}
        atomic(out / "training_plan.json", plan)
        atomic(status, {"status": "loading_model", "completed_phases": []})
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        random.seed(cfg["seed"])
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        model.config.use_cache = False
        if float(getattr(model.config, "attention_dropout", 0.0)) != 0.0:
            raise ValueError("unexpected base attention dropout")
        model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                    lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_target_modules"],
                    layers_to_transform=cfg["lora_layers"], bias="none", task_type=TaskType.CAUSAL_LM))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        coordinates, offset = [], 0
        for name, p in named:
            m = re.search(r"\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.", name)
            if not m or int(m.group(1)) not in cfg["lora_layers"] or p.dtype != torch.float32:
                raise ValueError("unexpected trainable parameter: " + name)
            coordinates.append({"name": name, "shape": list(p.shape), "start": offset,
                                "end": offset + p.numel(), "layer": int(m.group(1)),
                                "module": m.group(2), "factor": m.group(3)})
            offset += p.numel()
        if offset != 57344 or len(named) != len(cfg["lora_layers"]) * 4:
            raise ValueError("unexpected trainable coordinate count or layer coverage")
        atomic(out / "parameter_coordinates.json", {"selected_count": offset, "coordinates": coordinates})
        optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]),
                                      eps=cfg["adam_epsilon"], weight_decay=cfg["weight_decay"])
        checkpoint(model, optimizer, out / "initial", 0)
        completed = []
        for phase in ("warm", *cfg["operations"]):
            if phase != "warm":
                saved = load_file(str(out / "warm" / "final" / "adapter" / "adapter_model.safetensors"))
                result = set_peft_model_state_dict(model, saved, adapter_name="default")
                if result.unexpected_keys:
                    raise ValueError("warm adapter has unexpected parameters")
                reference = np.load(out / "warm" / "final_parameters.npy", allow_pickle=False)
                if not np.array_equal(reference, flat(params).cpu().numpy()):
                    raise ValueError("reloaded warm adapter differs from saved vector")
                state = torch.load(out / "warm" / "final" / "training_state.pt", map_location="cpu", weights_only=False)
                optimizer.load_state_dict(state["optimizer"])
                torch.manual_seed(cfg["seed"])
                torch.cuda.manual_seed_all(cfg["seed"])
            rows = phases[phase]
            phase_dir = out / phase
            phase_dir.mkdir()
            (phase_dir / "updates").mkdir()
            (phase_dir / "checkpoints").mkdir()
            counts = Counter()
            step = 0
            with (phase_dir / "train_log.jsonl").open("x", encoding="utf-8", newline="\n") as log:
                for start in range(0, len(rows), cfg["batch_size"]):
                    if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                        raise RuntimeError("disk reserve reached")
                    batch = rows[start:start + cfg["batch_size"]]
                    total_targets = sum(len(r["tokenized"]["input_ids"]) - r["tokenized"]["prompt_length"] for r in batch)
                    if not total_targets:
                        raise ValueError("empty target batch")
                    optimizer.zero_grad(set_to_none=True)
                    batch_loss = 0.0
                    for row in batch:
                        enc = row["tokenized"]
                        ids = torch.tensor([enc["input_ids"]], device="cuda", dtype=torch.long)
                        n = enc["prompt_length"]
                        output = model(input_ids=ids, use_cache=False)
                        logits = output.logits[0, n - 1:len(enc["input_ids"]) - 1, :].float()
                        losses = F.cross_entropy(logits, ids[0, n:], reduction="sum")
                        if not bool(torch.isfinite(losses)):
                            raise ValueError("nonfinite loss")
                        batch_loss += float(losses.detach())
                        (losses / total_targets).backward()
                        del ids, output, logits, losses
                    preclip = flat(params, gradients=True)
                    if not bool(torch.isfinite(preclip).all()):
                        raise ValueError("nonfinite gradient")
                    before = flat(params)
                    norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip_norm"], error_if_nonfinite=True))
                    postclip = flat(params, gradients=True)
                    optimizer.step()
                    update = flat(params) - before
                    if not bool(torch.isfinite(update).all()):
                        raise ValueError("nonfinite parameter update")
                    step += 1
                    np.savez_compressed(phase_dir / "updates" / f"step_{step:05d}.npz",
                                        preclip_gradient=preclip.cpu().numpy(),
                                        postclip_gradient=postclip.cpu().numpy(), actual_update=update.cpu().numpy())
                    counts.update(r["operation"] for r in batch)
                    entry = {"step": step, "samples_seen": start + len(batch), "batch_size": len(batch),
                             "target_tokens_including_eos": total_targets, "mean_token_nll": batch_loss / total_targets,
                             "preclip_gradient_l2": norm, "actual_update_l2": float(torch.linalg.vector_norm(update)),
                             "sample_ids": [r["sample_id"] for r in batch],
                             "elapsed_seconds": round(time.monotonic() - started, 1)}
                    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log.flush()
                    if step % cfg["checkpoint_interval_steps"] == 0:
                        checkpoint(model, optimizer, phase_dir / "checkpoints" / f"step_{step:05d}", step)
                    atomic(status, {"status": "training", "phase": phase, "step": step,
                                    "samples_seen": start + len(batch), "samples_total": len(rows),
                                    "completed_phases": completed, "last_mean_token_nll": batch_loss / total_targets,
                                    "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                                    "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                                    "disk_free_gib": round(shutil.disk_usage(out).free / 1024**3, 1),
                                    "updated_utc": datetime.now(timezone.utc).isoformat()})
                    print("SFT_STEP", phase, json.dumps(entry, ensure_ascii=False), flush=True)
            checkpoint(model, optimizer, phase_dir / "final", step)
            np.save(phase_dir / "final_parameters.npy", flat(params).cpu().numpy())
            atomic(phase_dir / "result.json", {"status": "complete", "phase": phase, "samples": len(rows),
                   "optimizer_steps": step, "operations": dict(counts),
                   "final_adapter_sha256": digest(phase_dir / "final" / "adapter" / "adapter_model.safetensors"),
                   "train_log_sha256": digest(phase_dir / "train_log.jsonl"),
                   "elapsed_seconds": round(time.monotonic() - started, 1)})
            completed.append(phase)
        atomic(status, {"status": "complete", "completed_phases": completed,
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
