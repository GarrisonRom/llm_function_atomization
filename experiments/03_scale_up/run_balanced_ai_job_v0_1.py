#!/usr/bin/env python3
"""Reuse the reviewed v0.2 AI-feedback implementations with isolated outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/balanced_synthetic_ai_feedback_v0_1"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("judge", "reward", "policy", "evaluate"))
    parser.add_argument("--operation", choices=("produce", "judge", "choose", "change"), required=True)
    args = parser.parse_args()
    import eval_scale_v0_1 as evaluation
    evaluation.CONFIG = CONFIG
    evaluation.OUTPUT = OUTPUT
    if args.job == "judge":
        import audit_local_llm_judge_v0_2 as module
        module.OUTPUT = OUTPUT
    elif args.job == "reward":
        import fit_ai_reward_v0_2 as module
        module.OUTPUT = OUTPUT
        module.CFG = CONFIG
    elif args.job == "policy":
        import train_scale_ai_rl_v0_2 as module
        module.OUTPUT = OUTPUT
        module.rule.PROMPTS = 1024
    else:
        import eval_scale_pairs_v0_2 as module
    sys.argv = [module.__file__, "--operation", args.operation]
    if args.job == "evaluate":
        sys.argv += ["--methods", "ai_rl"]
    start = time.perf_counter()
    print("BALANCED_AI_JOB_START", args.job, args.operation, flush=True)
    module.main()
    info = {"status": "complete", "job": args.job, "operation": args.operation,
            "wall_seconds_including_loading": time.perf_counter() - start,
            "config_sha256": digest(CONFIG), "wrapper_sha256": digest(Path(__file__)),
            "implementation": str(Path(module.__file__).relative_to(ROOT)),
            "implementation_sha256": digest(Path(module.__file__)),
            "policy_prompts": 1024 if args.job == "policy" else None}
    folder = OUTPUT / "job_metadata"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{args.operation}_{args.job}.json"
    with destination.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("BALANCED_AI_JOB_COMPLETE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
