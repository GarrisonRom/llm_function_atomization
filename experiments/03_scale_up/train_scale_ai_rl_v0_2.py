#!/usr/bin/env python3
"""Optional AI-reward REINFORCE for one operation from its scaled SFT adapter."""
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
import pilot_ai_rl_train_v0_2 as reward
import pilot_train_v0_1 as common
import train_scale_rule_rl_v0_1 as rule

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    DEST = OUTPUT / "adapters" / args.operation / "ai_rl"
    reward_dir = OUTPUT / f"local_ai_reward_{args.operation}"
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    result = json.loads((reward_dir / "result.json").read_text(encoding="utf8"))
    # Predeclared minimum diagnostic gate. Passing is not proof of robustness.
    eligible = (result.get("status") == "complete" and result.get("heldout_pairs", 0) >= 10
                and result.get("heldout_pair_accuracy_against_ai_preference", 0) >= 0.6
                and result.get("heldout_ai_verdict_rule_agreement", 0) >= 0.7)
    if not eligible:
        marker = reward_dir / "rl_gate.json"
        if marker.exists(): raise FileExistsError(marker)
        marker.write_text(json.dumps({"status": "not_run", "reason": "AI reward did not meet the predeclared diagnostic gate",
            "required": {"heldout_pairs": 10, "heldout_pair_accuracy": 0.6, "verdict_rule_agreement": 0.7}}, indent=2) + "\n", encoding="utf8")
        print("LOCAL_AI_RL_GATE_NOT_MET", flush=True); return
    source = OUTPUT / "pair_data" / f"{args.operation}_train.jsonl"
    pairs_manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf8"))
    if common.digest(source) != pairs_manifest["files"][source.name]["sha256"]: raise ValueError("Training pairs mismatch")
    rows = [json.loads(x) for x in source.open(encoding="utf8")]
    rows = [r for r in rows if r["task_kind"] == rule.KINDS[args.operation] and r["prompt_tokens"] <= 470 and r["target_tokens"] <= 150]
    rows.sort(key=lambda r: hashlib.sha256(("rule-rl|" + r["sample_id"]).encode()).hexdigest())
    rows = rows[:rule.PROMPTS]
    if len(rows) != rule.PROMPTS: raise ValueError("Insufficient matched policy prompts")
    comparator = json.loads((OUTPUT / "adapters" / args.operation / "rule_rl_sft/result.json").read_text(encoding="utf8"))
    id_hash = hashlib.sha256("\n".join(r["sample_id"] for r in rows).encode()).hexdigest()
    if comparator["ordered_sample_ids_sha256"] != id_hash: raise ValueError("Continued-SFT order mismatch")
    seed = cfg["seed"] + 31
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    reward_model = reward.load_model(cfg); reward_model.eval()
    for p in reward_model.parameters(): p.requires_grad_(False)
    payload = torch.load(reward_dir / "reward_head.pt", map_location="cuda", weights_only=True)
    head = torch.nn.Linear(payload["hidden_size"], 1, bias=False, device="cuda", dtype=torch.float32)
    head.weight.data.copy_(payload["weight"]); head.eval()
    for p in head.parameters(): p.requires_grad_(False)
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    init = OUTPUT / "adapters" / args.operation / "sft"
    policy = PeftModel.from_pretrained(base, init / "adapter", is_trainable=True); policy.eval()
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=rule.LR, weight_decay=0.0)
    DEST.mkdir(parents=True); torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter(); step = generated = groups_varied = reward_tokens = 0
    with (DEST / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log, \
         (DEST / "rollouts.jsonl").open("x", encoding="utf8", newline="\n") as rollout:
        for offset in range(0, len(rows), rule.PER_STEP):
            examples = rows[offset:offset + rule.PER_STEP]
            max_tokens = 160 if args.operation == "judge" else 128 if args.operation == "change" else 32
            encoded, generated_rows = rule.sampled(policy, tok, examples, max_tokens)
            texts = [reward.reward_text(row, item["response"]) for i, row in enumerate(examples)
                     for item in generated_rows[i * rule.GROUP:(i + 1) * rule.GROUP]]
            features, tokens = reward.embedding(reward_model, tok, texts); reward_tokens += tokens
            with torch.no_grad(): scores = head(features).squeeze(-1)
            group = scores.reshape(-1, rule.GROUP)
            centered = group - group.mean(dim=1, keepdim=True)
            varied = group.amax(dim=1) != group.amin(dim=1)
            groups_varied += int(varied.sum().item()); generated += len(generated_rows)
            advantage = (centered / (group.std(dim=1, keepdim=True, unbiased=False) + 1e-4)).clamp(-2, 2).reshape(-1).detach()
            optimizer.zero_grad(set_to_none=True); value = 0.0
            for i in range(0, len(encoded), rule.PER_STEP):
                part = encoded[i:i + rule.PER_STEP]
                batch = common.batch_pad(part, tok.pad_token_id, "cuda")
                loss = -(common.response_logp(policy, batch) * advantage[i:i + len(part)]).sum() / len(encoded)
                if not torch.isfinite(loss): raise ValueError("Non-finite AI reward policy loss")
                loss.backward(); value += float(loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_((p for p in policy.parameters() if p.requires_grad), 1.0)
            optimizer.step(); step += 1
            for item, score in zip(generated_rows, scores.tolist(), strict=True):
                item["rule_correct_diagnostic_only"] = item.pop("reward")
                item["ai_reward_score"] = score
                rollout.write(json.dumps(item, ensure_ascii=False) + "\n")
            entry = {"step": step, "prompts_seen": offset + len(examples), "generated": generated,
                     "groups_with_reward_variation": groups_varied, "loss": value,
                     "elapsed_seconds": round(time.perf_counter() - start, 2)}
            log.write(json.dumps(entry) + "\n"); log.flush()
            if step == 1 or step % 16 == 0: print("SCALE_AI_RL_STEP", json.dumps(entry), flush=True)
    torch.cuda.synchronize(); seconds = time.perf_counter() - start
    policy.save_pretrained(DEST / "adapter", safe_serialization=True)
    out = {"status": "complete", "method": "ai_rl", "operation": args.operation, "seed": seed,
        "training_prompts": len(rows), "optimizer_steps": step, "generated_responses": generated,
        "ordered_sample_ids_sha256": id_hash, "groups_with_reward_variation": groups_varied,
        "reward_model_input_tokens": reward_tokens, "learning_rate": rule.LR,
        "training_seconds_excluding_loading_and_save": seconds, "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "reward_head_sha256": common.digest(reward_dir / "reward_head.pt"),
        "script_sha256": common.digest(Path(__file__)),
        "limitations": ["RLAIF with a weak local Qwen judge, not human RLHF.",
                        "No KL penalty; reward hacking and forgetting are possible.",
                        "The reward judge sees source references during labeling; quality depends on those references.",
                        "Checker scores in rollouts are diagnostic only and are not used for policy gradients.",
                        "Reward-model heldout cases can appear among policy training inputs after its evaluation."]}
    (DEST / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_AI_RL_COMPLETE", json.dumps(out), flush=True)


if __name__ == "__main__": main()
