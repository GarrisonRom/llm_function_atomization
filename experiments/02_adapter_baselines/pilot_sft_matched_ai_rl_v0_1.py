#!/usr/bin/env python3
"""Continue SFT on the exact AI-reward policy pilot's 64 ordered prompts."""
from __future__ import annotations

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
import pilot_train_v0_1 as common
import pilot_eval_extended_v0_1 as evaluation

PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
OUTPUT = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
SOURCE = PILOT / "data/choose_candidate_train.jsonl"
ROLLOUTS = OUTPUT / "adapters/reinforce_ai_reward_v2/rollouts.jsonl"
METHOD = "sft_continue_matched_ai_rl_v1"


def main():
    dest = OUTPUT / "adapters" / METHOD
    eval_dest = OUTPUT / "evaluation_extended/choose" / METHOD
    if dest.exists() or eval_dest.exists():
        raise FileExistsError("Refusing to overwrite the matched SFT results")
    cfg = json.loads(common.CONFIG.read_text(encoding="utf8"))
    manifest = json.loads((PILOT / "data/manifest.json").read_text(encoding="utf8"))
    if (manifest["config_sha256"] != common.digest(common.CONFIG)
            or manifest["files"][SOURCE.name]["sha256"] != common.digest(SOURCE)):
        raise ValueError("Training source or configuration hash mismatch")
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf8")]
    reward = json.loads((OUTPUT / "reward_model_ai/result.json").read_text(encoding="utf8"))
    prefs = [json.loads(line) for line in (OUTPUT / "ai_preferences_v0_1.jsonl").open(encoding="utf8")]
    held = {x["sample_id"] for x in prefs if x["case_id"] in set(reward["heldout_case_ids"])}
    rows = [row for row in rows if row["sample_id"] not in held]
    seed = cfg["seed"] + 5
    random.Random(seed).shuffle(rows)
    rows = rows[:64]
    rollouts = [json.loads(line) for line in ROLLOUTS.open(encoding="utf8")]
    if len(rollouts) != 256:
        raise ValueError("AI reward pilot does not contain the expected 256 rollouts")
    actual_order = [rollouts[i]["sample_id"] for i in range(0, len(rollouts), 4)]
    if any(len({r["sample_id"] for r in rollouts[i:i + 4]}) != 1 for i in range(0, 256, 4)):
        raise ValueError("Rollout grouping differs from the documented four responses per prompt")
    if actual_order != [r["sample_id"] for r in rows]:
        raise ValueError("Refusing a comparison with different prompt order")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, PILOT / "adapters/choose/sft/adapter", is_trainable=True)
    model.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5, weight_decay=0.0)
    dest.mkdir(parents=True)
    start = time.perf_counter()
    steps = tokens = 0
    with (dest / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for offset in range(0, len(rows), 4):
            examples = rows[offset:offset + 4]
            batch = common.batch_pad([common.tokenized(tokenizer, x, x["target"], cfg) for x in examples],
                                     tokenizer.pad_token_id, "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at {offset}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            steps += 1
            tokens += int(batch["attention_mask"].sum())
            record = {"step": steps, "prompts_seen": offset + len(examples), "loss": float(loss.detach().cpu())}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if steps == 1 or steps % 4 == 0:
                print("MATCHED_AI_RL_SFT", json.dumps(record), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    result = {"status": "complete", "method": METHOD, "operation": "choose", "seed": seed,
              "starting_adapter": "pilot_four_operations_v0_1/adapters/choose/sft", "training_prompts": len(rows),
              "optimizer_steps": steps, "learning_rate": 1e-5, "prompts_per_step": 4,
              "training_seconds_excluding_model_loading_and_save": seconds,
              "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "training_tokens": tokens, "source_training_sha256": common.digest(SOURCE),
              "matched_rollouts_sha256": common.digest(ROLLOUTS), "script_sha256": common.digest(Path(__file__)),
              "notes": ["Exact same starting adapter, 64 training inputs and ordering, and 16 updates as AI reward RL v2.",
                        "SFT uses reference answers; RL uses sampled answers and an AI-trained reward head.",
                        "The RL group requires additional generation and scoring; compute is not matched."]}
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("MATCHED_AI_RL_SFT_COMPLETE", json.dumps(result), flush=True)
    validation = PILOT / "data/choose_candidate_validation.jsonl"
    if common.digest(validation) != manifest["files"][validation.name]["sha256"]:
        raise ValueError("Validation hash mismatch")
    validation_rows = [json.loads(line) for line in validation.open(encoding="utf8")]
    cfg["max_new_tokens"]["choose"] = 384
    model.eval()
    evaluation.do_condition(model, tokenizer, validation_rows, "choose", "sft", cfg, eval_dest)
    print("MATCHED_AI_RL_SFT_EVALUATED", flush=True)


if __name__ == "__main__":
    main()
