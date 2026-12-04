#!/usr/bin/env python3
"""Compare token-gradient reconstruction in bf16 and fp32 on the failed batch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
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


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def compare(a, b):
    norm_a = float(torch.linalg.vector_norm(a))
    norm_b = float(torch.linalg.vector_norm(b))
    delta = float(torch.linalg.vector_norm(a - b))
    cosine = float(torch.dot(a, b) / (norm_a * norm_b)) if norm_a and norm_b else None
    return {"norm_sum": norm_a, "norm_batch": norm_b, "absolute_difference": delta,
            "relative_error_vs_batch": delta / max(norm_b, 1e-12), "cosine": cosine}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sft-config", required=True)
    args = ap.parse_args()
    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    sft_cfg = json.loads((ROOT / args.sft_config).read_text(encoding="utf-8"))
    output, sft = ROOT / cfg["output_directory"], ROOT / cfg["sft_directory"]
    capture = output / "capture"
    status = json.loads((capture / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "failed_or_interrupted" or status.get("last_branch") != 1:
        raise ValueError("expected the failed first capture branch")
    selection = output / "plan" / "private_selection.jsonl"
    manifest = json.loads((output / "plan" / "manifest.json").read_text(encoding="utf-8"))
    if digest(selection) != manifest["selection_sha256"]:
        raise ValueError("selection changed")
    rows = [json.loads(line) for line in selection.open(encoding="utf-8")]
    part = list(cfg["samples_per_operation"])[0]
    rows = [r for r in rows if r["partition"] == part]
    rows.sort(key=lambda r: (keyhash(cfg["selection_seed"], "batch_order", r["sample_id"]),
                             r["sample_id"].encode("utf-8")))
    rows = rows[:cfg["batch_size"]]
    tokens = sum(r["tokenized"]["answer_length"] + 1 for r in rows)
    coordinate_file = sft / "parameter_coordinates.json"
    coordinates = json.loads(coordinate_file.read_text(encoding="utf-8"))
    warm = sft / "warm" / "final"
    out = output / "precision_diagnostic_v0_1"
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    atomic(out / "status.json", {"status": "initializing", "batch_size": len(rows), "target_tokens": tokens})
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        vectors, comparisons = {}, {}
        for label, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            torch.manual_seed(cfg["seed"])
            model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                        torch_dtype=dtype, attn_implementation="sdpa").to("cuda")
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
                raise ValueError("warm adapter mismatch")
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            if [n for n, _ in named] != [c["name"] for c in coordinates["coordinates"]]:
                raise ValueError("coordinate names differ")
            params = [p for _, p in named]
            if not np.array_equal(flat(params).cpu().numpy(), np.load(sft / "warm" / "final_parameters.npy")):
                raise ValueError("warm parameter vector differs")
            model.zero_grad(set_to_none=True)
            g_sum = torch.zeros(coordinates["selected_count"], dtype=torch.float32, device="cuda")
            done_tokens = 0
            last_update = 0.0
            for index, row in enumerate(rows):
                enc = row["tokenized"]
                prompt, length = enc["prompt_length"], enc["answer_length"]
                ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device="cuda")
                out_model = model(input_ids=ids, use_cache=False)
                logits = out_model.logits[0, prompt - 1:len(enc["input_ids"]) - 1, :].float()
                losses = F.cross_entropy(logits, ids[0, prompt:], reduction="none")
                if label == "bf16":
                    path = capture / "sequences" / row["anonymous_answer_id"] / "token_gradients.npy"
                    meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
                    if meta["status"] != "captured_pending_batch_validation" or digest(path) != meta["gradient_sha256"]:
                        raise ValueError("saved token gradient provenance mismatch")
                    arr = np.load(path, mmap_mode="r", allow_pickle=False)
                    if arr.shape != (length + 1, coordinates["selected_count"]):
                        raise ValueError("saved token gradient shape mismatch")
                    for t in range(length + 1):
                        g_sum.add_(torch.from_numpy(np.array(arr[t], copy=True)).to("cuda"), alpha=1.0 / tokens)
                else:
                    for t in range(length + 1):
                        values = torch.autograd.grad(losses[t], params, retain_graph=True)
                        vec = torch.cat([g.detach().float().reshape(-1) for g in values])
                        g_sum.add_(vec, alpha=1.0 / tokens)
                        done_tokens += 1
                        if time.monotonic() - last_update > 10:
                            atomic(out / "status.json", {"status": "diagnosing", "precision": label,
                                   "answer_index": index, "tokens_done": done_tokens, "tokens_total": tokens,
                                   "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                                   "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                                   "elapsed_seconds": round(time.monotonic() - started, 1),
                                   "updated_utc": datetime.now(timezone.utc).isoformat()})
                            last_update = time.monotonic()
                        del values, vec
                (losses.sum() / tokens).backward()
                del ids, out_model, logits, losses
            batch = flat(params, gradients=True)
            if not bool(torch.isfinite(batch).all() and torch.isfinite(g_sum).all()):
                raise ValueError("nonfinite diagnostic gradients")
            comparisons[label] = compare(g_sum, batch)
            vectors[label + "_sum"] = g_sum.cpu().numpy()
            vectors[label + "_batch"] = batch.cpu().numpy()
            del model, params, named, g_sum, batch
            torch.cuda.empty_cache()
            atomic(out / "status.json", {"status": "diagnosing", "completed_precision": label,
                   "elapsed_seconds": round(time.monotonic() - started, 1)})
        ba = torch.from_numpy(vectors["bf16_batch"])
        bb = torch.from_numpy(vectors["fp32_batch"])
        denom = float(torch.linalg.vector_norm(ba) * torch.linalg.vector_norm(bb))
        cross = float(torch.dot(ba, bb) / denom) if denom else None
        np.savez_compressed(out / "gradients.npz", **vectors)
        atomic(out / "result.json", {"status": "complete", "answers": len(rows), "target_tokens": tokens,
            "anonymous_answer_ids": [r["anonymous_answer_id"] for r in rows], "comparisons": comparisons,
            "cross_precision_batch_cosine": cross, "original_bf16_error": status["error"],
            "model_checkpoint_sha256": digest(warm / "adapter" / "adapter_model.safetensors"),
            "parameter_coordinates_sha256": digest(coordinate_file), "script_sha256": digest(Path(__file__)),
            "tf32": False, "gradient_vectors_sha256": digest(out / "gradients.npz"),
            "elapsed_seconds": round(time.monotonic() - started, 1)})
        atomic(out / "status.json", {"status": "complete", "comparisons": comparisons,
                                      "cross_precision_batch_cosine": cross})
    except BaseException as exc:
        atomic(out / "status.json", {"status": "failed_or_interrupted", "error": str(exc),
               "traceback": traceback.format_exc(), "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()
