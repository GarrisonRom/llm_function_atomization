#!/usr/bin/env python3
"""Capture unscaled token NLL gradients in real, common-start SFT branches."""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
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

from train_sft_baselines import digest, flat, keyhash

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, obj):
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def assign(params, vector):
    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(vector[offset:offset+n].reshape_as(p))
            offset += n
    if offset != vector.numel():
        raise ValueError("parameter vector size mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sft-config", required=True)
    ap.add_argument("--base-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--run-name", default="capture")
    args = ap.parse_args()
    if re.fullmatch(r"capture(?:_[A-Za-z0-9_]+)?", args.run_name) is None:
        raise ValueError("invalid capture run name")
    if args.base_dtype != "float32":
        raise ValueError("this version is reserved for the float32 precision diagnostic outcome")
    cfg_path, sft_cfg_path = ROOT / args.config, ROOT / args.sft_config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sft_cfg = json.loads(sft_cfg_path.read_text(encoding="utf-8"))
    output, sft = ROOT / cfg["output_directory"], ROOT / cfg["sft_directory"]
    diagnostic_path = output / "precision_diagnostic_v0_1" / "result.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    if (diagnostic.get("status") != "complete" or
            diagnostic["comparisons"]["fp32"]["relative_error_vs_batch"] >
            cfg["max_relative_batch_gradient_reconstruction_error"]):
        raise ValueError("fp32 precision diagnostic has not passed the frozen reconstruction limit")
    plan = output / "plan"
    manifest = json.loads((plan / "manifest.json").read_text(encoding="utf-8"))
    selection_path = plan / "private_selection.jsonl"
    if (manifest["status"] != "plan_frozen_not_yet_captured" or
            manifest["selection_sha256"] != digest(selection_path) or
            manifest["config_sha256"] != digest(cfg_path)):
        raise ValueError("capture plan or config changed")
    warm = sft / "warm" / "final"
    result = json.loads((sft / "warm" / "result.json").read_text(encoding="utf-8"))
    if result["status"] != "complete" or result["final_adapter_sha256"] != digest(warm / "adapter" / "adapter_model.safetensors"):
        raise ValueError("warm checkpoint is incomplete or changed")
    coordinate_file = sft / "parameter_coordinates.json"
    coord = json.loads(coordinate_file.read_text(encoding="utf-8"))
    if coord["selected_count"] != cfg["trainable_parameter_count_expected"]:
        raise ValueError("unexpected parameter coordinate count")
    if cfg["gpu_max_memory_fraction"] > 0.45 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource limits exceed agreed contract")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU free memory")
    free = shutil.disk_usage(output).free
    required = manifest["expected_uncompressed_gradient_bytes"] + int(
        (cfg["disk_min_remaining_gib"] + cfg["disk_extra_headroom_gib"]) * 1024**3)
    if free < required:
        raise RuntimeError("insufficient space for complete frozen capture plan")
    rows = [json.loads(line) for line in selection_path.open(encoding="utf-8")]
    partitions = list(cfg["samples_per_operation"])
    rows.sort(key=lambda r: (partitions.index(r["partition"]),
                             keyhash(cfg["selection_seed"], "batch_order", r["sample_id"]),
                             r["sample_id"].encode("utf-8")))
    if len(rows) != manifest["samples"]:
        raise ValueError("capture row count mismatch")
    run = output / args.run_name
    run.mkdir(exist_ok=False)
    (run / "sequences").mkdir()
    (run / "updates").mkdir()
    status = run / "status.json"
    started = time.monotonic()
    atomic(status, {"status": "loading_model", "total_sequences": len(rows)})
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        if args.base_dtype == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                    torch_dtype=torch.float32 if args.base_dtype == "float32" else torch.bfloat16,
                    attn_implementation="sdpa").to("cuda")
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=sft_cfg["lora_r"], lora_alpha=sft_cfg["lora_alpha"],
                    lora_dropout=sft_cfg["lora_dropout"], target_modules=sft_cfg["lora_target_modules"],
                    layers_to_transform=sft_cfg["lora_layers"], bias="none", task_type=TaskType.CAUSAL_LM))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        incompatible = set_peft_model_state_dict(model, load_file(str(warm / "adapter" / "adapter_model.safetensors")),
                                                  adapter_name="default")
        if incompatible.unexpected_keys:
            raise ValueError("warm adapter state has unexpected keys")
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if [n for n, _ in named] != [x["name"] for x in coord["coordinates"]]:
            raise ValueError("parameter names/order differ from warm checkpoint")
        for (name, p), entry in zip(named, coord["coordinates"], strict=True):
            if list(p.shape) != entry["shape"] or p.dtype != torch.float32:
                raise ValueError("parameter shape/dtype mismatch: " + name)
        params = [p for _, p in named]
        ref = np.load(sft / "warm" / "final_parameters.npy", allow_pickle=False)
        if not np.array_equal(ref, flat(params).cpu().numpy()):
            raise ValueError("loaded adapter differs from warm parameter vector")
        common = torch.as_tensor(ref, dtype=torch.float32, device="cuda").clone()
        opt_state_file = warm / "training_state.pt"
        saved_state = torch.load(opt_state_file, map_location="cpu", weights_only=False)["optimizer"]
        optimizer = torch.optim.AdamW(params, lr=sft_cfg["learning_rate"], betas=tuple(sft_cfg["adam_betas"]),
                                      eps=sft_cfg["adam_epsilon"], weight_decay=sft_cfg["weight_decay"])
        info = {"status": "capturing", "config_sha256": digest(cfg_path),
                "sft_config_sha256": digest(sft_cfg_path), "script_sha256": digest(Path(__file__)),
                "selection_sha256": digest(selection_path), "coordinate_sha256": digest(coordinate_file),
                "warm_adapter_sha256": digest(warm / "adapter" / "adapter_model.safetensors"),
                "warm_optimizer_state_sha256": digest(opt_state_file), "gradient_semantics": cfg["gradient_semantics"],
                "checkpoint_semantics": cfg["checkpoint_semantics"],
                "base_dtype": args.base_dtype,
                "tf32_disabled": args.base_dtype == "float32",
                "precision_diagnostic_sha256": digest(diagnostic_path),
                "precision_difference": "warm adapter and optimizer state were obtained with a bf16 base; this branch is an fp32 forward/backward and AdamW continuation from those stored tensors",
                "token_mask": "prompt and padding excluded; tokenized answer included; terminal EOS recorded for training but excluded from windows; any tokenizer specials appearing inside the answer remain answer tokens",
                "raw_gradient_dtype": "float32", "parameter_coordinates": str(coordinate_file.relative_to(ROOT))}
        atomic(run / "provenance.json", info)
        public = run / "anonymous_answers.jsonl"
        with public.open("x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps({"anonymous_answer_id": row["anonymous_answer_id"],
                    "anonymous_group_id": keyhash("anonymous-group", row["material_group_id"]),
                    "partition": row["partition"], "answer_length": row["tokenized"]["answer_length"]},
                    separators=(",", ":")) + "\n")
        completed, done_tokens, last_progress, branch = 0, 0, 0.0, 0
        max_err = 0.0
        with (run / "train_log.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for partition in partitions:
                split_rows = [r for r in rows if r["partition"] == partition]
                for start in range(0, len(split_rows), cfg["batch_size"]):
                    batch = split_rows[start:start + cfg["batch_size"]]
                    if shutil.disk_usage(output).free < cfg["disk_min_remaining_gib"] * 1024**3:
                        raise RuntimeError("disk reserve reached before branch")
                    branch += 1
                    assign(params, common)
                    # Optimizer step counters can be CPU tensors.  A deep copy
                    # prevents one branch's optimizer.step() from mutating the
                    # saved common-start state used by a later branch.
                    optimizer.load_state_dict(copy.deepcopy(saved_state))
                    optimizer.zero_grad(set_to_none=True)
                    targets = sum(len(r["tokenized"]["input_ids"]) - r["tokenized"]["prompt_length"] for r in batch)
                    if targets == 0:
                        raise ValueError("empty batch targets")
                    reconstruct = torch.zeros(coord["selected_count"], dtype=torch.float32, device="cuda")
                    batch_meta = []
                    for row in batch:
                        enc = row["tokenized"]
                        prompt, length, all_ids = enc["prompt_length"], enc["answer_length"], enc["input_ids"]
                        if len(all_ids) != prompt + length + 1 or length < cfg["min_window_tokens"]:
                            raise ValueError("answer/token accounting differs")
                        seq = run / "sequences" / row["anonymous_answer_id"]
                        seq.mkdir()
                        partial = seq / "token_gradients.npy.partial"
                        arr = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                                        shape=(length + 1, coord["selected_count"]))
                        inputs = torch.tensor([all_ids], dtype=torch.long, device="cuda")
                        output_model = model(input_ids=inputs, use_cache=False)
                        logits = output_model.logits[0, prompt-1:len(all_ids)-1, :].float()
                        losses = F.cross_entropy(logits, inputs[0, prompt:], reduction="none")
                        if not bool(torch.isfinite(losses).all()):
                            raise ValueError("nonfinite target losses")
                        np.save(seq / "token_losses.npy", losses.detach().cpu().numpy())
                        before = flat(params, gradients=True)
                        for t in range(length + 1):
                            grads = torch.autograd.grad(losses[t], params, retain_graph=True)
                            v = torch.cat([g.detach().float().reshape(-1) for g in grads])
                            if not bool(torch.isfinite(v).all()):
                                raise ValueError("nonfinite per-token gradient")
                            arr[t] = v.cpu().numpy()
                            reconstruct.add_(v, alpha=1.0 / targets)
                            del grads, v
                            if (t + 1) % 32 == 0:
                                arr.flush()
                            if time.monotonic() - last_progress >= 10:
                                atomic(status, {"status": "capturing", "partition": partition, "branch": branch,
                                    "completed_sequences": completed, "total_sequences": len(rows),
                                    "completed_target_tokens_including_eos": done_tokens,
                                    "current_answer_anonymous": row["anonymous_answer_id"],
                                    "current_tokens_done": t + 1, "current_tokens_total": length + 1,
                                    "elapsed_seconds": round(time.monotonic() - started, 1),
                                    "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                                    "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                                    "disk_free_gib": round(shutil.disk_usage(output).free / 1024**3, 1),
                                    "updated_utc": datetime.now(timezone.utc).isoformat()})
                                last_progress = time.monotonic()
                        if not torch.equal(before, flat(params, gradients=True)):
                            raise ValueError("per-token autograd altered batch .grad")
                        (losses.sum() / targets).backward()
                        arr.flush()
                        del arr
                        os.replace(partial, seq / "token_gradients.npy")
                        starts, ends = [], []
                        for w in range(cfg["min_window_tokens"], min(cfg["max_window_tokens"], length) + 1):
                            for s in range(length - w + 1):
                                starts.append(s)
                                ends.append(s + w)
                        expected = sum(length - w + 1 for w in range(cfg["min_window_tokens"],
                                       min(cfg["max_window_tokens"], length) + 1))
                        if len(starts) != expected:
                            raise ValueError("window count mismatch")
                        np.savez_compressed(seq / "span_index.npz", start=np.asarray(starts, dtype=np.uint32),
                                            end=np.asarray(ends, dtype=np.uint32))
                        meta = {"status": "captured_pending_batch_validation", "anonymous_answer_id": row["anonymous_answer_id"],
                                "partition": partition, "branch": branch, "answer_length": length,
                                "gradient_shape": [length + 1, coord["selected_count"]], "span_count": expected,
                                "terminal_eos_gradient_row": length, "gradient_sha256": digest(seq / "token_gradients.npy"),
                                "span_index_sha256": digest(seq / "span_index.npz")}
                        atomic(seq / "metadata.json", meta)
                        batch_meta.append((seq, meta))
                        completed += 1
                        done_tokens += length + 1
                        del inputs, output_model, logits, losses, before
                    actual = flat(params, gradients=True)
                    den = max(float(torch.linalg.vector_norm(actual)), 1e-12)
                    err = float(torch.linalg.vector_norm(reconstruct - actual)) / den
                    if not math.isfinite(err) or err > cfg["max_relative_batch_gradient_reconstruction_error"]:
                        raise RuntimeError("token gradients failed batch reconstruction: " + str(err))
                    max_err = max(max_err, err)
                    preclip = actual.clone()
                    before = flat(params)
                    norm = float(torch.nn.utils.clip_grad_norm_(params, sft_cfg["clip_norm"], error_if_nonfinite=True))
                    postclip = flat(params, gradients=True)
                    optimizer.step()
                    update = flat(params) - before
                    if not bool(torch.isfinite(update).all()):
                        raise ValueError("nonfinite actual update")
                    np.savez_compressed(run / "updates" / f"branch_{branch:05d}.npz",
                        preclip_gradient=preclip.cpu().numpy(), postclip_gradient=postclip.cpu().numpy(),
                        actual_update=update.cpu().numpy())
                    for seq, meta in batch_meta:
                        meta["status"] = "batch_reconstruction_verified"
                        meta["batch_gradient_reconstruction_relative_error"] = err
                        atomic(seq / "metadata.json", meta)
                    entry = {"branch": branch, "partition": partition, "batch_size": len(batch),
                             "anonymous_answer_ids": [r["anonymous_answer_id"] for r in batch],
                             "target_tokens_including_eos": targets, "reconstruction_relative_error": err,
                             "preclip_gradient_l2": norm, "actual_update_l2": float(torch.linalg.vector_norm(update)),
                             "completed_sequences": completed, "elapsed_seconds": round(time.monotonic() - started, 1)}
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print("CAPTURE_BRANCH", json.dumps(entry), flush=True)
        atomic(status, {"status": "complete", "completed_sequences": completed, "total_sequences": len(rows),
                        "completed_target_tokens_including_eos": done_tokens, "branches": branch,
                        "max_batch_reconstruction_relative_error": max_err,
                        "anonymous_answers_sha256": digest(public), "train_log_sha256": digest(run / "train_log.jsonl"),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "completed_sequences": locals().get("completed", 0),
                        "completed_target_tokens_including_eos": locals().get("done_tokens", 0),
                        "last_branch": locals().get("branch", 0),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
