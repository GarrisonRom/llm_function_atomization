#!/usr/bin/env python3
"""Fit a reward head from local AI judgments of sampled training responses."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_ai_rl_train_v0_2 as reward
import pilot_train_v0_1 as common
from transformers import AutoTokenizer

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
CFG = ROOT / "configs/training/scale_four_operations_v0_1.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    DEST = OUTPUT / f"local_ai_reward_{args.operation}"
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(CFG.read_text(encoding="utf8"))
    data = OUTPUT / "nlft_data" / args.operation / "examples.jsonl"
    judgments = OUTPUT / f"local_ai_judge_{args.operation}" / "judgments.jsonl"
    records = {r["sample_id"]: r for r in (json.loads(x) for x in data.open(encoding="utf8"))}
    marks = [json.loads(x) for x in judgments.open(encoding="utf8")]
    if len(records) != len(marks) or {r["sample_id"] for r in marks} != set(records): raise ValueError("Judge/candidate IDs differ")
    # The local AI judges the sampled response; the reference answer is treated as
    # a source-provided winner. Keep imperfect judgments as labeled; report their
    # independent rule agreement instead of silently filtering errors away.
    pairs = []
    for mark in marks:
        row = records[mark["sample_id"]]
        if mark["ai_verdict"] != "incorrect" or row["output"] == row["standard_answer"]: continue
        pairs.append({"case_id": row["sample_id"], "sample_id": row["sample_id"],
                      "instruction": row["instruction"], "chosen": row["standard_answer"], "rejected": row["output"],
                      "ai_explanation": mark["ai_explanation"], "checker_agrees": not row["correct"],
                      "task_kind": row["task_kind"], "preference_source": "local_ai_verdict_plus_source_reference"})
    pairs.sort(key=lambda p: hashlib.sha256(("ai-reward-heldout|" + p["case_id"]).encode()).hexdigest())
    held_count = max(1, len(pairs) // 5)
    if len(pairs) < 40:
        DEST.mkdir(parents=True)
        (DEST / "result.json").write_text(json.dumps({"status": "insufficient_data", "pairs": len(pairs),
            "reason": "Fewer than 40 AI-generated strict pairs; no reward model or AI-reward RL is trained."}, indent=2) + "\n", encoding="utf8")
        print("AI_REWARD_INSUFFICIENT_PAIRS", len(pairs), flush=True); return
    held, train = pairs[:held_count], pairs[held_count:]
    seed = cfg["seed"] + 44
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="right")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = reward.load_model(cfg); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    texts = []
    for pair in pairs: texts.extend([reward.reward_text(pair, pair["chosen"]), reward.reward_text(pair, pair["rejected"])])
    vectors = []
    for i in range(0, len(texts), 8):
        x, _ = reward.embedding(model, tok, texts[i:i + 8]); vectors.append(x.cpu())
    features = torch.cat(vectors).reshape(len(pairs), 2, -1)
    test_features = features[:held_count].to("cuda"); train_features = features[held_count:].to("cuda")
    head = torch.nn.Linear(features.shape[-1], 1, bias=False, device="cuda", dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=0.01)
    start = time.perf_counter()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        scores = head(train_features).squeeze(-1)
        loss = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); optimizer.step()
    with torch.no_grad():
        train_scores = head(train_features).squeeze(-1); test_scores = head(test_features).squeeze(-1)
        train_correct = int((train_scores[:, 0] > train_scores[:, 1]).sum().item())
        test_correct = int((test_scores[:, 0] > test_scores[:, 1]).sum().item())
    DEST.mkdir(parents=True)
    torch.save({"weight": head.weight.detach().cpu(), "hidden_size": features.shape[-1]}, DEST / "reward_head.pt")
    with (DEST / "pairs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for idx, row in enumerate(pairs):
            f.write(json.dumps({**row, "reward_split": "heldout" if idx < held_count else "train"}, ensure_ascii=False) + "\n")
    result = {"status": "complete", "operation": args.operation, "pairs": len(pairs), "train_pairs": len(train), "heldout_pairs": len(held),
        "train_pair_accuracy": train_correct / len(train), "heldout_pair_accuracy_against_ai_preference": test_correct / len(held),
        "ai_incorrect_verdict_rule_agreement": sum(x["checker_agrees"] for x in pairs) / len(pairs),
        "heldout_ai_verdict_rule_agreement": sum(x["checker_agrees"] for x in held) / len(held),
        "head_fit_seconds": time.perf_counter() - start, "seed": seed,
        "candidate_sha256": common.digest(data), "judge_sha256": common.digest(judgments),
        "head_sha256": common.digest(DEST / "reward_head.pt"), "script_sha256": common.digest(Path(__file__)),
        "limitations": ["Local Qwen judge saw the source reference and is not a strong independent teacher.",
                        "Only AI-declared wrong model responses form pairs; the reference answer is treated as preferred.",
                        "Heldout pair accuracy measures agreement with AI-produced preferences, not human preferences.",
                        "Rule agreement is a narrow task-specific check, not semantic rationale verification."]}
    (DEST / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("LOCAL_AI_REWARD_FIT", json.dumps(result), flush=True)


if __name__ == "__main__": main()
