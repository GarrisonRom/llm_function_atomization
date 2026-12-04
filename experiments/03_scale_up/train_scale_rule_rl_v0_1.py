#!/usr/bin/env python3
"""Compare verifier-reward REINFORCE and continued SFT from a common adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_train_v0_1 as common

CONFIG = ROOT / "configs/training/scale_four_operations_v0_1.json"
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
KINDS = {"produce": "number", "judge": "table_judge", "choose": "table_choice", "change": "python"}
PROMPTS = 512
GROUP = 4
PER_STEP = 4
LR = 1e-5


def sampled(model, tok, rows, max_tokens):
    chats = [tok.apply_chat_template([{"role": "user", "content": r["instruction"]}], tokenize=False,
             add_generation_prompt=True, enable_thinking=False) for r in rows]
    batch = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            num_return_sequences=GROUP, max_new_tokens=max_tokens, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, use_cache=True)
    tail = output[:, batch["input_ids"].shape[1]:]
    items, records = [], []
    for i, row in enumerate(rows):
        prompt = batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist()
        for k in range(GROUP):
            ids = tail[i * GROUP + k].tolist()
            if tok.eos_token_id in ids: ids = ids[:ids.index(tok.eos_token_id) + 1]
            text = tok.decode(ids, skip_special_tokens=True).strip()
            reward = float(evaluation.score(row, text)["proxy_success"])
            items.append({"input_ids": prompt + ids, "labels": [-100] * len(prompt) + ids})
            records.append({"sample_id": row["sample_id"], "response": text, "reward": reward,
                            "input_tokens": len(prompt), "output_tokens": len(ids)})
    return items, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=tuple(KINDS))
    parser.add_argument("--method", required=True, choices=("rule_rl", "rule_rl_sft"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    source = OUTPUT / "pair_data" / f"{args.operation}_train.jsonl"
    manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
    if common.digest(source) != manifest["files"][source.name]["sha256"]: raise ValueError("Pair data mismatch")
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    rows = [r for r in rows if r["task_kind"] == KINDS[args.operation] and r["prompt_tokens"] <= 470 and r["target_tokens"] <= 150]
    rows.sort(key=lambda r: hashlib.sha256(("rule-rl|" + r["sample_id"]).encode()).hexdigest())
    rows = rows[:PROMPTS]
    if len(rows) < PROMPTS: raise ValueError(f"Only {len(rows)} eligible training inputs")
    init = OUTPUT / "adapters" / args.operation / "sft"
    if json.loads((init / "result.json").read_text(encoding="utf8"))["status"] != "complete": raise ValueError("Incomplete SFT start")
    dest = OUTPUT / "adapters" / args.operation / args.method
    if dest.exists(): raise FileExistsError(dest)
    seed = cfg["seed"] + 31
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, init / "adapter", is_trainable=True)
    model.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=0.0)
    dest.mkdir(parents=True); torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter(); steps = signal_groups = total_groups = generated = tokens = 0
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        rollout_path = dest / "rollouts.jsonl"
        with rollout_path.open("x", encoding="utf8", newline="\n") as rollout:
            for offset in range(0, len(rows), PER_STEP):
                batch_rows = rows[offset:offset + PER_STEP]
                optimizer.zero_grad(set_to_none=True)
                if args.method == "rule_rl_sft":
                    encoded = [common.tokenized(tok, row, row["target"], cfg) for row in batch_rows]
                    batch = common.batch_pad(encoded, tok.pad_token_id, "cuda")
                    loss = model(**batch, use_cache=False).loss
                    if not torch.isfinite(loss): raise ValueError("Non-finite continued SFT loss")
                    loss.backward(); value = float(loss.detach().cpu()); tokens += int(batch["attention_mask"].sum())
                else:
                    max_tokens = 160 if args.operation == "judge" else 128 if args.operation == "change" else 32
                    encoded, generated_rows = sampled(model, tok, batch_rows, max_tokens)
                    rewards = torch.tensor([x["reward"] for x in generated_rows], device="cuda").reshape(-1, GROUP)
                    centered = rewards - rewards.mean(dim=1, keepdim=True)
                    signal_groups += int((rewards.amax(dim=1) != rewards.amin(dim=1)).sum().item())
                    total_groups += len(batch_rows); generated += len(generated_rows)
                    advantage = (centered / (rewards.std(dim=1, keepdim=True, unbiased=False) + 1e-4)).reshape(-1).detach()
                    value = 0.0
                    for start_part in range(0, len(encoded), PER_STEP):
                        part = encoded[start_part:start_part + PER_STEP]
                        batch = common.batch_pad(part, tok.pad_token_id, "cuda")
                        loss = -(common.response_logp(model, batch) * advantage[start_part:start_part + len(part)]).sum() / len(encoded)
                        if not torch.isfinite(loss): raise ValueError("Non-finite RL loss")
                        loss.backward(); value += float(loss.detach().cpu()); tokens += int(batch["attention_mask"].sum())
                    for record in generated_rows: rollout.write(json.dumps(record, ensure_ascii=False) + "\n")
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step(); steps += 1
                entry = {"step": steps, "prompts_seen": offset + len(batch_rows), "loss": value,
                         "generated": generated, "groups_with_reward_variation": signal_groups,
                         "elapsed_seconds": round(time.perf_counter() - start, 2)}
                log.write(json.dumps(entry) + "\n"); log.flush()
                if steps == 1 or steps % 16 == 0: print("SCALE_RULE_RL_STEP", args.operation, args.method, json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": args.method, "operation": args.operation, "seed": seed,
        "task_kind": KINDS[args.operation], "training_prompts": len(rows), "optimizer_steps": steps,
        "starting_adapter_result_sha256": common.digest(init / "result.json"), "source_pairs_sha256": common.digest(source),
        "ordered_sample_ids_sha256": hashlib.sha256("\n".join(r["sample_id"] for r in rows).encode()).hexdigest(),
        "learning_rate": LR, "generated_responses": generated, "reward_groups": total_groups,
        "groups_with_reward_variation": signal_groups, "processed_tokens_approx": tokens,
        "training_seconds_excluding_loading_and_save": seconds, "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "script_sha256": common.digest(Path(__file__)),
        "notes": ["Uses binary program/source-reference reward, not human or AI feedback.",
                  "On-policy REINFORCE with group-normalized advantages and no KL penalty; not PPO or GRPO.",
                  "The verifier is a proxy and may be exploited; hidden training cases are used for code reward.",
                  "Matched continued SFT has the same start, prompt order and steps, but different information and compute."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_RULE_RL_COMPLETE", args.operation, args.method, json.dumps(result), flush=True)


if __name__ == "__main__": main()
