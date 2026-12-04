#!/usr/bin/env python3
"""Fit a tiny AI-preference reward model and use it in online REINFORCE.

Feedback is 19 Codex-adjudicated candidate pairs, not human feedback. The
reward model is fitted only on the training portion of those pairs. Policy
updates sample responses online from the same starting SFT adapter used by
the previous rule-reward experiment. This is RLAIF, not RLHF.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import pilot_online_choose_v0_1 as online
import pilot_train_v0_1 as common

PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
OUTPUT = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
PREFERENCES = OUTPUT / "ai_preferences_v0_1.jsonl"
MAX_RESPONSE = 24
POLICY_LR = 1e-5
REWARD_LR = 2e-3
GROUP_SIZE = 4
PROMPTS_PER_STEP = 4
TRAIN_PROMPTS = 64


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def reward_text(row, response):
    return "Task:\n" + row["instruction"] + "\n\nCandidate response:\n" + response


def load_model(cfg):
    model = AutoModelForSequenceClassification.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        num_labels=1, torch_dtype=torch.bfloat16, attn_implementation="sdpa", ignore_mismatched_sizes=True)
    model.config.pad_token_id = model.config.eos_token_id
    return model.to("cuda")


def embedding(model, tokenizer, texts):
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=False,
                      add_special_tokens=False).to("cuda")
    tokenizer.padding_side = old_padding_side
    with torch.inference_mode():
        output = model.model(**batch, use_cache=False).last_hidden_state
        indices = batch["attention_mask"].sum(dim=1) - 1
        hidden = output[torch.arange(len(texts), device="cuda"), indices]
    return hidden.float(), int(batch["attention_mask"].sum())


def fit_reward(cfg, tokenizer, pairs, dest):
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    seed = cfg["seed"] + 4; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = load_model(cfg); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    texts = []
    for pair in pairs: texts.extend([reward_text(pair, pair["chosen"]), reward_text(pair, pair["rejected"])])
    features = []; token_count = 0
    for start in range(0, len(texts), 8):
        batch, tokens = embedding(model, tokenizer, texts[start:start + 8]); features.append(batch.cpu()); token_count += tokens
    vectors = torch.cat(features).reshape(len(pairs), 2, -1)
    order = sorted(range(len(pairs)), key=lambda i: hashlib.sha256(pairs[i]["case_id"].encode()).hexdigest())
    held = order[:4]; train = order[4:]
    train_pairs = vectors[train].to("cuda"); held_pairs = vectors[held].to("cuda")
    torch.manual_seed(seed)
    head = torch.nn.Linear(vectors.shape[-1], 1, bias=False, device="cuda", dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=REWARD_LR, weight_decay=0.01)
    history = []; start = time.perf_counter()
    for step in range(100):
        optimizer.zero_grad(set_to_none=True)
        scores = head(train_pairs).squeeze(-1)
        loss = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); optimizer.step()
        if step in (0, 9, 49, 99): history.append({"step": step + 1, "loss": float(loss.detach().cpu())})
    with torch.no_grad():
        train_scores = head(train_pairs).squeeze(-1); held_scores = head(held_pairs).squeeze(-1)
        train_correct = int((train_scores[:, 0] > train_scores[:, 1]).sum())
        held_correct = int((held_scores[:, 0] > held_scores[:, 1]).sum())
    torch.save({"weight": head.weight.detach().cpu(), "hidden_size": vectors.shape[-1]}, dest / "reward_head.pt")
    result = {"status": "complete", "method": "frozen_qwen3_embedding_pairwise_reward_head",
              "pairs": len(pairs), "train_pairs": len(train), "heldout_pairs": len(held),
              "train_case_ids": [pairs[i]["case_id"] for i in train], "heldout_case_ids": [pairs[i]["case_id"] for i in held],
              "train_correct": train_correct, "heldout_correct": held_correct, "steps": 100,
              "fit_seconds_head_only": time.perf_counter() - start, "feature_input_tokens": token_count,
              "feedback_sha256": digest(PREFERENCES), "history": history,
              "feedback_source": "Codex assistant LLM judgments, rule audited, not human reviewed",
              "limitations": ["Only 4 heldout pairs; pairwise accuracy is highly uncertain.",
                              "Frozen base embeddings plus a linear head are a minimal reward-model pilot.",
                              "The same AI labels also informed the NLFT pilot."]}
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    del model; torch.cuda.empty_cache()
    print("AI_REWARD_FIT_COMPLETE", json.dumps(result), flush=True)
    return result


def score_rewards(reward_model, tokenizer, head, examples, rollout):
    texts = []
    for i, row in enumerate(examples):
        for item in rollout[i * GROUP_SIZE:(i + 1) * GROUP_SIZE]:
            texts.append(reward_text(row, item["response"]))
    hidden, tokens = embedding(reward_model, tokenizer, texts)
    with torch.no_grad(): scores = head(hidden).squeeze(-1)
    return scores, tokens


def train_policy(cfg, tokenizer, reward_result, dest):
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    seed = cfg["seed"] + 5; random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rows = [json.loads(line) for line in (PILOT / "data/choose_candidate_train.jsonl").open(encoding="utf8")]
    heldout_cases = set(reward_result["heldout_case_ids"])
    heldout_samples = {pair["sample_id"] for pair in [json.loads(line) for line in PREFERENCES.open(encoding="utf8")]
                       if pair["case_id"] in heldout_cases}
    rows = [row for row in rows if row["sample_id"] not in heldout_samples]
    random.Random(seed).shuffle(rows); rows = rows[:TRAIN_PROMPTS]
    reward_model = load_model(cfg); reward_model.eval()
    for p in reward_model.parameters(): p.requires_grad_(False)
    payload = torch.load(OUTPUT / "reward_model_ai/reward_head.pt", map_location="cuda", weights_only=True)
    head = torch.nn.Linear(payload["hidden_size"], 1, bias=False, device="cuda", dtype=torch.float32)
    head.weight.data.copy_(payload["weight"]); head.eval()
    for p in head.parameters(): p.requires_grad_(False)
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    policy = PeftModel.from_pretrained(base, PILOT / "adapters/choose/sft/adapter", is_trainable=True)
    policy.eval()
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=POLICY_LR, weight_decay=0.0)
    log = (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n")
    rollout_file = (dest / "rollouts.jsonl").open("x", encoding="utf8", newline="\n")
    start = time.perf_counter(); step = 0; reward_tokens = sampled = 0; mean_rewards = []
    for offset in range(0, len(rows), PROMPTS_PER_STEP):
        examples = rows[offset:offset + PROMPTS_PER_STEP]
        items, rollouts = online.sampled_rows(policy, tokenizer, examples)
        scores, tokens = score_rewards(reward_model, tokenizer, head, examples, rollouts)
        reward_tokens += tokens; sampled += len(rollouts)
        grouped = scores.reshape(len(examples), GROUP_SIZE)
        # A bounded group-relative advantage avoids saturating raw reward scores.
        advantages = (grouped - grouped.mean(dim=1, keepdim=True))
        advantages = (advantages / (grouped.std(dim=1, keepdim=True, unbiased=False) + 1e-4)).clamp(-2, 2).reshape(-1).detach()
        optimizer.zero_grad(set_to_none=True); loss_value = 0.0
        for micro in range(0, len(items), PROMPTS_PER_STEP):
            part = items[micro:micro + PROMPTS_PER_STEP]
            batch = common.batch_pad(part, tokenizer.pad_token_id, "cuda")
            loss = -(common.response_logp(policy, batch) * advantages[micro:micro + len(part)]).sum() / len(items)
            loss.backward(); loss_value += float(loss.detach().cpu())
        torch.nn.utils.clip_grad_norm_((p for p in policy.parameters() if p.requires_grad), 1.0)
        optimizer.step(); step += 1; mean_rewards.append(float(scores.mean().cpu()))
        for item, score in zip(rollouts, scores.tolist(), strict=True):
            # Discard the previous rule reward: policy training sees only the AI-trained reward model.
            item.pop("reward", None); item["ai_reward_score"] = score
            rollout_file.write(json.dumps(item, ensure_ascii=False) + "\n")
        entry = {"step": step, "prompts_seen": offset + len(examples), "sampled": sampled,
                 "reward_mean": mean_rewards[-1], "loss": loss_value}
        log.write(json.dumps(entry) + "\n"); log.flush()
        if step == 1 or step % 4 == 0: print("AI_RL_TRAIN", json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    policy.save_pretrained(dest / "adapter", safe_serialization=True); log.close(); rollout_file.close()
    result = {"status": "complete", "method": "reinforce_ai_reward", "operation": "choose",
              "starting_adapter": "pilot_four_operations_v0_1/adapters/choose/sft", "training_prompts": len(rows),
              "optimizer_steps": step, "online_rollouts": sampled, "feedback_pairs_train": reward_result["train_pairs"],
              "reward_model_input_tokens": reward_tokens, "learning_rate": POLICY_LR,
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "reward_head_sha256": digest(OUTPUT / "reward_model_ai/reward_head.pt"),
              "notes": ["Online REINFORCE uses scalar scores from an AI-feedback-trained reward head with bounded normalized group advantages.",
                        "No human labels and no KL penalty: this is an exploratory RLAIF pilot, not RLHF.",
                        "V2 removes V1's raw-score clipping, which saturated most groups; reward quality remains weak."]}
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("AI_RL_COMPLETE", json.dumps(result), flush=True)


def main():
    cfg = json.loads(common.CONFIG.read_text(encoding="utf8"))
    pairs = [json.loads(line) for line in PREFERENCES.open(encoding="utf8")]
    if len(pairs) < 8: raise ValueError("Not enough strict AI preferences")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="right")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    reward_result = json.loads((OUTPUT / "reward_model_ai/result.json").read_text(encoding="utf8"))
    tokenizer.padding_side = "left"
    train_policy(cfg, tokenizer, reward_result, OUTPUT / "adapters/reinforce_ai_reward_v2")


if __name__ == "__main__": main()
