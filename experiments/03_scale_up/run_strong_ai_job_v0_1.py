#!/usr/bin/env python3
"""Use 8B to judge; use the existing 1.7B setup for reward/policy/evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1"
TRAIN_CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
JUDGE_CONFIG = ROOT / "configs/training/strong_ai_judge_qwen3_8b_v0_1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("judge", "reward", "policy", "evaluate"))
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--scope", choices=("balanced", "natural"), default="balanced")
    args = parser.parse_args()
    if args.scope == "natural" and args.job != "judge":
        raise ValueError("Natural samples are diagnostic only")
    output = OUTPUT / "natural" if args.scope == "natural" else OUTPUT
    import eval_scale_v0_1 as evaluation
    evaluation.CONFIG = JUDGE_CONFIG if args.job == "judge" else TRAIN_CONFIG
    evaluation.OUTPUT = output
    if args.job == "judge":
        import audit_local_llm_judge_v0_2 as module
        module.OUTPUT = output
    elif args.job == "reward":
        import fit_ai_reward_v0_2 as module
        module.OUTPUT = output
        module.CFG = TRAIN_CONFIG
    elif args.job == "policy":
        import train_scale_ai_rl_v0_2 as module
        module.OUTPUT = output
        module.rule.PROMPTS = 1024
    else:
        import eval_scale_pairs_v0_2 as module
    sys.argv = [module.__file__, "--operation", args.operation]
    if args.job == "evaluate":
        sys.argv += ["--methods", "ai_rl"]
    start = time.perf_counter()
    module.main()
    info = {"status": "complete", "job": args.job, "scope": args.scope, "operation": args.operation,
            "wall_seconds_including_loading": time.perf_counter() - start,
            "config_sha256": sha(evaluation.CONFIG), "wrapper_sha256": sha(Path(__file__)),
            "implementation_sha256": sha(Path(module.__file__))}
    folder = output / "job_metadata"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{args.operation}_{args.job}.json").open("x", encoding="utf8", newline="\n") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("STRONG_AI_JOB_COMPLETE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
