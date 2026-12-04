#!/usr/bin/env python3
"""Create operation-specific AI-feedback experiments without changing active code.

The generated files are derived from the checked-in exploratory v0.1 scripts;
replacement counts are checked so source changes cannot silently alter them.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def create(source, target, replacements):
    text = (HERE / source).read_text(encoding="utf8")
    for before, after, count in replacements:
        actual = text.count(before)
        if actual != count:
            raise ValueError(f"{source}: expected {count} occurrences of {before!r}, found {actual}")
        text = text.replace(before, after)
    destination = HERE / target
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(text, encoding="utf8", newline="\n")
    print("CREATED", target)


ops_parser = ('    parser = argparse.ArgumentParser()\n'
              '    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))\n'
              '    args = parser.parse_args()\n')

create("audit_local_llm_judge_v0_1.py", "audit_local_llm_judge_v0_2.py", [
    ('import collections\n', 'import argparse\nimport collections\n', 1),
    ('DEST = OUTPUT / "local_ai_judge_choose"\n', '', 1),
    ('def main():\n', 'def main():\n' + ops_parser + '    DEST = OUTPUT / f"local_ai_judge_{args.operation}"\n', 1),
    ('OUTPUT / "nlft_data/choose/examples.jsonl"', 'OUTPUT / "nlft_data" / args.operation / "examples.jsonl"', 1),
    ('These judgments are diagnostic and are not used for RLAIF in this run.',
     'These AI judgments may be used for RLAIF if a predeclared reward diagnostic gate passes.', 1),
    ('"status": "complete", "model": cfg["model"]', '"status": "complete", "operation": args.operation, "model": cfg["model"]', 1),
])

create("fit_ai_reward_v0_1.py", "fit_ai_reward_v0_2.py", [
    ('import hashlib\n', 'import argparse\nimport hashlib\n', 1),
    ('DEST = OUTPUT / "local_ai_reward_choose"\n', '', 1),
    ('def main():\n', 'def main():\n' + ops_parser + '    DEST = OUTPUT / f"local_ai_reward_{args.operation}"\n', 1),
    ('OUTPUT / "nlft_data/choose/examples.jsonl"', 'OUTPUT / "nlft_data" / args.operation / "examples.jsonl"', 1),
    ('OUTPUT / "local_ai_judge_choose/judgments.jsonl"', 'OUTPUT / f"local_ai_judge_{args.operation}" / "judgments.jsonl"', 1),
    ('"status": "complete", "pairs": len(pairs)', '"status": "complete", "operation": args.operation, "pairs": len(pairs)', 1),
])

create("train_scale_ai_rl_v0_1.py", "train_scale_ai_rl_v0_2.py", [
    ('"""Optional AI-reward REINFORCE from the scaled Choose SFT adapter."""',
     '"""Optional AI-reward REINFORCE for one operation from its scaled SFT adapter."""', 1),
    ('import hashlib\n', 'import argparse\nimport hashlib\n', 1),
    ('DEST = OUTPUT / "adapters/choose/ai_rl"\n', '', 1),
    ('def main():\n', 'def main():\n' + ops_parser + '    DEST = OUTPUT / "adapters" / args.operation / "ai_rl"\n    reward_dir = OUTPUT / f"local_ai_reward_{args.operation}"\n', 1),
    ('OUTPUT / "local_ai_reward_choose/result.json"', 'reward_dir / "result.json"', 1),
    ('OUTPUT / "local_ai_reward_choose/rl_gate.json"', 'reward_dir / "rl_gate.json"', 1),
    ('OUTPUT / "pair_data/choose_train.jsonl"', 'OUTPUT / "pair_data" / f"{args.operation}_train.jsonl"', 1),
    ('r["task_kind"] == "table_choice"', 'r["task_kind"] == rule.KINDS[args.operation]', 1),
    ('OUTPUT / "adapters/choose/rule_rl_sft/result.json"', 'OUTPUT / "adapters" / args.operation / "rule_rl_sft/result.json"', 1),
    ('OUTPUT / "local_ai_reward_choose/reward_head.pt"', 'reward_dir / "reward_head.pt"', 2),
    ('OUTPUT / "adapters/choose/sft"', 'OUTPUT / "adapters" / args.operation / "sft"', 1),
    ('encoded, generated_rows = rule.sampled(policy, tok, examples, 32)',
     'max_tokens = 160 if args.operation == "judge" else 128 if args.operation == "change" else 32\n            encoded, generated_rows = rule.sampled(policy, tok, examples, max_tokens)', 1),
    ('"operation": "choose", "seed": seed', '"operation": args.operation, "seed": seed', 1),
])

create("eval_scale_pairs_v0_1.py", "eval_scale_pairs_v0_2.py", [
    ('"rule_rl", "rule_rl_sft"))', '"rule_rl", "rule_rl_sft", "ai_rl"))', 1),
])
