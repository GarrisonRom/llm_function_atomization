#!/usr/bin/env python3
"""Tiny online rule-reward policy gradient and continuing-SFT pilot.

Both conditions continue the same Choose SFT adapter and see the same 256
training prompts once. REINFORCE samples four responses per prompt; it uses
a leave-one-out baseline and an exact, rule-computed binary reward. It is not
PPO, GRPO or RLHF. Only candidate_train is opened.
"""
from __future__ import annotations

import argparse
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
import pilot_eval_v0_2 as evaluator
import pilot_train_v0_1 as trainer

OUTPUT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
GROUP_SIZE = 4
PROMPTS_PER_STEP = 4
MAX_NEW_TOKENS = 24
LEARNING_RATE = 1e-5


def sampled_rows(model, tokenizer, examples):
    chats = [tokenizer.apply_chat_template(
        [{"role": "user", "content": row["instruction"]}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for row in examples]
    batch = tokenizer(chats, return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        generated = model.generate(
            **batch, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, num_return_sequences=GROUP_SIZE,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id, use_cache=True)
    generated = generated[:, batch["input_ids"].shape[1]:]
    items, rollouts = [], []
    for i, row in enumerate(examples):
        prompt = batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist()
        expected = evaluator.infer_choice(row["context"]["case"])
        for k in range(GROUP_SIZE):
            response = generated[i * GROUP_SIZE + k].tolist()
            if tokenizer.eos_token_id in response:
                response = response[:response.index(tokenizer.eos_token_id) + 1]
            text = tokenizer.decode(response, skip_special_tokens=True).strip()
            reward = float(evaluator.choose_parse(text) == expected)
            items.append({"input_ids": prompt + response,
                          "labels": [-100] * len(prompt) + response})
            rollouts.append({"sample_id": row["sample_id"], "response": text,
                             "reward": reward, "output_tokens": len(response),
                             "input_tokens": len(prompt)})
    return items, rollouts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["sft_continue", "reinforce"])
    args = parser.parse_args()
    cfg = json.loads(trainer.CONFIG.read_text(encoding="utf8"))
    manifest_path = OUTPUT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    data_path = OUTPUT / "data/choose_candidate_train.jsonl"
    if trainer.digest(trainer.CONFIG) != manifest["config_sha256"]:
        raise ValueError("Config hash mismatch")
    if trainer.digest(data_path) != manifest["files"][data_path.name]["sha256"]:
        raise ValueError("Training data hash mismatch")
    init = OUTPUT / "adapters/choose/sft"
    if json.loads((init / "result.json").read_text(encoding="utf8"))["status"] != "complete":
        raise ValueError("The common SFT starting adapter is incomplete")
    dest = OUTPUT / "adapters/choose" / args.method
    dest.mkdir(parents=True, exist_ok=False)
    seed = cfg["seed"] + 1
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rows = [json.loads(line) for line in data_path.open(encoding="utf8")]
    random.Random(seed).shuffle(rows)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                                              padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("ONLINE_LOAD", args.method, flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        ROOT / cfg["model"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, init / "adapter", is_trainable=True)
    # Disable dropout for both conditions; REINFORCE must score the same sampling distribution.
    model.eval()
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=LEARNING_RATE, weight_decay=0.0)
    history = (dest / "train_log.jsonl").open("x", encoding="utf8")
    rollout_file = (dest / "rollouts.jsonl").open("x", encoding="utf8") if args.method == "reinforce" else None
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps = signal_groups = all_groups = sampled = correct = input_tokens = output_tokens = 0
    for offset in range(0, len(rows), PROMPTS_PER_STEP):
        examples = rows[offset:offset + PROMPTS_PER_STEP]
        optim.zero_grad(set_to_none=True)
        if args.method == "sft_continue":
            items = [trainer.tokenized(tokenizer, row, row["target"], cfg) for row in examples]
            batch = trainer.batch_pad(items, tokenizer.pad_token_id, "cuda")
            loss = model(**batch, use_cache=False).loss
            loss.backward()
            loss_value = float(loss.detach().cpu())
            input_tokens += int(batch["attention_mask"].sum())
        else:
            items, rollouts = sampled_rows(model, tokenizer, examples)
            rewards = [item["reward"] for item in rollouts]
            advantages = []
            for group_start in range(0, len(rewards), GROUP_SIZE):
                group = rewards[group_start:group_start + GROUP_SIZE]
                all_groups += 1
                signal_groups += int(min(group) != max(group))
                advantages.extend((r - (sum(group) - r) / (GROUP_SIZE - 1)) for r in group)
            sampled += len(rollouts)
            correct += sum(rewards)
            input_tokens += sum(item["input_tokens"] for item in rollouts)
            output_tokens += sum(item["output_tokens"] for item in rollouts)
            for item in rollouts:
                rollout_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            loss_value = 0.0
            for micro in range(0, len(items), PROMPTS_PER_STEP):
                part = items[micro:micro + PROMPTS_PER_STEP]
                batch = trainer.batch_pad(part, tokenizer.pad_token_id, "cuda")
                advantage = torch.tensor(advantages[micro:micro + len(part)], device="cuda")
                # Each microbatch contributes to the mean over all sampled responses.
                loss = -(trainer.response_logp(model, batch) * advantage).sum() / len(items)
                loss.backward()
                loss_value += float(loss.detach().cpu())
        if not torch.isfinite(torch.tensor(loss_value)):
            raise ValueError("Non-finite loss")
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optim.step()
        steps += 1
        entry = {"step": steps, "prompts_seen": min(offset + len(examples), len(rows)),
                 "loss": loss_value, "elapsed_seconds": time.perf_counter() - start}
        if args.method == "reinforce":
            entry.update(sampled=sampled, rewarded=int(correct), signal_groups=signal_groups)
        history.write(json.dumps(entry) + "\n")
        history.flush()
        if steps == 1 or steps % 8 == 0:
            print("ONLINE_TRAIN", args.method, json.dumps(entry), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    history.close()
    if rollout_file:
        rollout_file.close()
    result = {"status": "complete", "operation": "choose", "method": args.method,
              "starting_adapter": "adapters/choose/sft", "prompts": len(rows),
              "optimizer_steps": steps, "seed": seed, "learning_rate": LEARNING_RATE,
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "input_tokens_sampling_or_training": input_tokens,
              "output_tokens_sampled": output_tokens, "rollouts": sampled,
              "rewarded_rollouts": int(correct), "groups": all_groups,
              "groups_with_reward_variation": signal_groups,
              "source_training_sha256": trainer.digest(data_path),
              "start_adapter_result_sha256": trainer.digest(init / "result.json"),
              "generator_sha256": trainer.digest(Path(__file__)),
              "notes": ["One candidate-train pass from the same SFT adapter.",
                        "REINFORCE uses four online samples, a binary rule reward and leave-one-out group baseline; no KL term.",
                        "Different methods have different computation and sampling costs.",
                        "Rule reward is not human feedback."]}
    (dest / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("ONLINE_TRAIN_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
