#!/usr/bin/env python3
"""Exploratory Qwen3/PEFT NLFT port using response-specific AI critiques.

The probability comparisons and saliency scales follow the pinned official
implementation. Qwen3 uses its native AutoModel interface; saliency clustering
is applied per response so tokens from two examples cannot cross-contaminate.
"""
from __future__ import annotations

import hashlib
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
sys.path.insert(0, str(Path(__file__).parent))
import pilot_train_v0_1 as common

OUTPUT = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
SOURCE = OUTPUT / "nlft_examples_ai_critiques_v0_2.jsonl"
CONFIG = common.CONFIG
OFFICIAL_COMMIT = "ef88576ac685c2ecd12f7471985340bc08180832"
THRESHOLD = 1.5
CORRECT_THRESHOLD = 0.95
CLUSTER_DISTANCE = 0.4


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def prompt(tokenizer, instruction, kind, judgment=None, answer=None):
    content = instruction
    if kind == "judge":
        if not judgment: raise ValueError("An incorrect response requires a response-specific critique")
        content = ("Write a bad response to the task. Your response should contain the weaknesses "
                   "mentioned in the judgment below.\n\n### Task:\n" + instruction +
                   "\n\n### Judgment:\n" + judgment)
    if kind == "standard":
        content = ("The task and standard answer are as follows. Refer to the standard answer and "
                   "give your response.\n\n### Task:\n" + instruction + "\n\n### Standard answer:\n" + (answer or ""))
    return tokenizer.apply_chat_template([{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def make_triplet(tokenizer, row, cfg):
    extras = {"base": prompt(tokenizer, row["instruction"], "base"),
              "standard": prompt(tokenizer, row["instruction"], "standard", answer=row["standard_answer"])}
    wrap = prompt(tokenizer, row["instruction"], "judge", judgment=row["judgment"]) if not row["correct"] else extras["base"]
    response = tokenizer.encode(row["output"], add_special_tokens=False) + [tokenizer.eos_token_id]
    triplet = {}
    for name, text in (("wrap", wrap), ("base", extras["base"]), ("correct", extras["standard"])):
        ids = tokenizer.encode(text, add_special_tokens=False) + response
        prompt_len = len(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) > cfg["max_total_tokens"]:
            raise ValueError(f"Oversized NLFT example {row['case_id']}:{row['candidate']}")
        triplet[name] = {"input_ids": ids, "labels": [-100] * prompt_len + response,
                         "prompt_len": prompt_len}
    return {"triplet": triplet, "correct": bool(row["correct"]), "case_id": row["case_id"],
            "candidate": row["candidate"]}


def pad_triplets(items, pad_id, device):
    n = max(len(item["triplet"][name]["input_ids"]) for item in items for name in ("wrap", "base", "correct"))
    fields = {name: {"ids": [], "labels": [], "mask": []} for name in ("wrap", "base", "correct")}
    for item in items:
        for name in fields:
            r = item["triplet"][name]; pad = n - len(r["input_ids"])
            fields[name]["ids"].append(r["input_ids"] + [pad_id] * pad)
            fields[name]["labels"].append(r["labels"] + [-100] * pad)
            fields[name]["mask"].append([1] * len(r["input_ids"]) + [0] * pad)
    return {name: {"input_ids": torch.tensor(v["ids"], device=device),
                   "labels": torch.tensor(v["labels"], device=device),
                   "attention_mask": torch.tensor(v["mask"], device=device)} for name, v in fields.items()}


def token_values(logits, labels):
    """Return per-example log probabilities and hidden states for response tokens."""
    shifted = labels[:, 1:]
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    result = []
    for b in range(labels.shape[0]):
        mask = shifted[b].ne(-100)
        ids = shifted[b][mask]
        values = log_probs[b][mask].gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        result.append((values, mask))
    return result


def cluster_mask(hidden, salient):
    """Port the official cosine-distance phrase expansion per response."""
    out = torch.zeros_like(salient, dtype=torch.bool)
    indices = torch.nonzero(salient, as_tuple=False).flatten().tolist()
    for idx in indices:
        center = hidden[idx]
        out[idx] = True
        left = idx - 1
        while left >= 0 and (1 - F.cosine_similarity(center[None], hidden[left][None]).item()) > CLUSTER_DISTANCE:
            out[left] = True; center = (center + hidden[left]) / 2; left -= 1
        center = hidden[idx]; right = idx + 1
        while right < len(hidden) and (1 - F.cosine_similarity(center[None], hidden[right][None]).item()) > CLUSTER_DISTANCE:
            out[right] = True; center = (center + hidden[right]) / 2; right += 1
    return out


def loss_for_batch(model, batch, items):
    ordered = [batch[name] for name in ("wrap", "base", "correct")]
    ids = torch.cat([x["input_ids"] for x in ordered], dim=0)
    masks = torch.cat([x["attention_mask"] for x in ordered], dim=0)
    output = model(input_ids=ids, attention_mask=masks, output_hidden_states=True, use_cache=False)
    b = len(items)
    logits = output.logits.float().chunk(3, dim=0)
    hidden = output.hidden_states[-1].chunk(3, dim=0)
    values = {name: token_values(logits[i], batch[name]["labels"]) for i, name in enumerate(("wrap", "base", "correct"))}
    nll_values = [x[0] for x in values["wrap"]]
    nll = -torch.cat(nll_values).mean()
    branch_losses = []
    for i, item in enumerate(items):
        wrap_lp = values["wrap"][i][0]
        base_lp = values["base"][i][0]
        correct_lp = values["correct"][i][0]
        p_wrap = wrap_lp.detach().exp(); p_base = base_lp.exp(); p_correct = correct_lp.detach().exp()
        if item["correct"]:
            ratio = p_correct / CORRECT_THRESHOLD
            correct_indices = ratio > 1
            salient = cluster_mask(hidden[1][i][:-1][values["base"][i][1]], correct_indices)
            scale = (1 + (((p_correct - CORRECT_THRESHOLD) / (1 - CORRECT_THRESHOLD)) ** 5)).detach()
            scale2 = (ratio ** 0.3).detach(); scale3 = (ratio ** 0.6).detach()
            scale3[salient] = scale2[salient]; scale3[correct_indices] = scale[correct_indices]
            branch_losses.append(-(scale3 * base_lp).mean())
        else:
            ratio1 = p_wrap / p_base.detach(); ratio2 = p_wrap / p_correct
            unlike = (ratio1 > 1.5) & (ratio2 > 1.5) & (p_wrap > 0.01)
            scale2 = p_correct ** 0.5
            if float(unlike.float().mean()) > 0.06: scale2 = torch.zeros_like(scale2)
            adjusted = p_base.clone(); adjusted[unlike] = 1 - p_base[unlike]
            adjusted = adjusted.clamp_min(1e-5)
            salient = cluster_mask(hidden[1][i][:-1][values["base"][i][1]], unlike)
            scale = (2 / (1 + torch.exp(-(ratio1 - THRESHOLD)))).detach()
            scale2[salient] = 0; scale2[unlike] = scale[unlike]
            branch_losses.append(-(scale2 * adjusted.log()).mean())
    return 10 * (nll + torch.stack(branch_losses).mean()), {"nll": float(nll.detach().cpu()),
        "branch": float(torch.stack(branch_losses).mean().detach().cpu())}


def main():
    dest = OUTPUT / "adapters/nlft_ai_critiques_v2"
    if dest.exists(): raise FileExistsError(dest)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    records = [json.loads(line) for line in SOURCE.open(encoding="utf8")]
    dest.mkdir(parents=True)
    seed = cfg["seed"] + 3; random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    rows = [make_triplet(tokenizer, row, cfg) for row in records]
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.train(); optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"])
    log = (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n")
    order_rng = random.Random(seed); start = time.perf_counter(); step = seen = 0; losses = []; tokens = 0
    # Per-example branches match the upstream script's micro_batch_size=1.
    batch_size = 1
    accumulation_steps = 4
    for epoch in range(cfg["train_epochs"]):
        order = list(range(len(rows))); order_rng.shuffle(order); optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(order), batch_size):
            items = [rows[i] for i in order[offset:offset + batch_size]]
            batch = pad_triplets(items, tokenizer.pad_token_id, "cuda")
            loss, parts = loss_for_batch(model, batch, items)
            if not torch.isfinite(loss): raise ValueError(f"Non-finite NLFT loss at {epoch}:{offset}")
            (loss / accumulation_steps).backward(); value = float(loss.detach().cpu()); losses.append(value); seen += len(items)
            tokens += sum(int(x["attention_mask"].sum()) for x in batch.values())
            if ((offset // batch_size + 1) % accumulation_steps == 0 or offset + batch_size >= len(order)):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                item = {"epoch": epoch + 1, "step": step, "examples_seen": seen, "loss": value, **parts}
                log.write(json.dumps(item) + "\n"); log.flush()
                if step == 1 or step % 8 == 0: print("NLFT_TRAIN", json.dumps(item), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True); log.close()
    result = {"status": "complete", "method": "nlft_ai_critiques_v2", "operation": "choose", "examples": len(rows),
              "epochs": cfg["train_epochs"], "optimizer_steps": step, "example_exposures": seen,
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "mean_microbatch_loss": sum(losses) / len(losses), "source_feedback_sha256": digest(SOURCE),
              "config_sha256": digest(CONFIG), "official_nlft_commit": OFFICIAL_COMMIT,
              "hyperparameters": {"threshold": THRESHOLD, "correct_threshold": CORRECT_THRESHOLD,
                                  "cluster_distance": CLUSTER_DISTANCE},
              "notes": ["Exploratory Qwen3 port; exact numerical equivalence to official code not established.",
                        "Uses Qwen3 AutoModel and current PEFT instead of the official LLaMA wrapper.",
                        "Uses per-example clustering and upstream-style bad-response judgment prompt.",
                        "Uses wrap labels with wrap logits for NLL; upstream forward uses base labels at that position.",
                        "Qwen template, LoRA targets, optimizer schedule and data differ from upstream.",
                        "AI feedback is not human feedback and remains pending human review."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("NLFT_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__": main()
