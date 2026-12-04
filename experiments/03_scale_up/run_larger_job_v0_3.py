#!/usr/bin/env python3
"""Run one v0.2 job using the reviewed v0.1 implementations and larger paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_2"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
OPS = ("produce", "judge", "choose", "change")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("sft", "evaluate_main", "build_pairs", "build_feedback", "nlft", "pairs", "rule_rl", "evaluate_methods", "ai_judge", "ai_reward", "ai_rl", "evaluate_ai"))
    parser.add_argument("--operation", choices=OPS)
    parser.add_argument("--method")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--conditions", nargs="+")
    args = parser.parse_args()
    if args.job != "build_pairs" and not args.operation:
        raise ValueError("This job requires an operation")
    import eval_scale_v0_1 as evaluation
    evaluation.CONFIG = CONFIG
    evaluation.OUTPUT = OUTPUT
    if args.job == "sft":
        import train_scale_sft_v0_1 as module
        module.CONFIG = CONFIG; module.OUTPUT = OUTPUT
        sys.argv = [module.__file__, "--operation", args.operation]
    elif args.job == "evaluate_main":
        module = evaluation
        sys.argv = [module.__file__, "--operation", args.operation, "--conditions", *(args.conditions or ["sft", "sft_skill"])]
    elif args.job == "build_pairs":
        import build_scale_pairs_v0_1 as module
        module.DATA = OUTPUT / "data"; module.DEST = OUTPUT / "pair_data"
        module.QUOTAS = {"produce": {"number": 4000}, "judge": {"table_judge": 4000},
                         "choose": {"table_choice": 2500, "mcq": 1500},
                         "change": {"python": 2500, "redact": 1500}}
        sys.argv = [module.__file__]
    elif args.job == "build_feedback":
        import build_scale_nlft_feedback_v0_1 as module
        module.OUTPUT = OUTPUT; module.MAX_EXAMPLES = 2048
        sys.argv = [module.__file__, "--operation", args.operation]
    elif args.job == "nlft":
        import train_scale_nlft_v0_1 as module
        module.CONFIG = CONFIG; module.OUTPUT = OUTPUT
        sys.argv = [module.__file__, "--operation", args.operation, "--method", args.method]
    elif args.job == "pairs":
        import train_scale_pairs_v0_1 as module
        module.CONFIG = CONFIG; module.OUTPUT = OUTPUT
        sys.argv = [module.__file__, "--operation", args.operation, "--method", args.method]
    elif args.job == "rule_rl":
        import train_scale_rule_rl_v0_1 as module
        module.CONFIG = CONFIG; module.OUTPUT = OUTPUT; module.PROMPTS = 1024
        sys.argv = [module.__file__, "--operation", args.operation, "--method", args.method]
    elif args.job == "evaluate_methods":
        import eval_scale_pairs_v0_1 as module
        sys.argv = [module.__file__, "--operation", args.operation, "--methods", *(args.methods or [])]
    elif args.job == "ai_judge":
        import audit_local_llm_judge_v0_2 as module
        module.OUTPUT = OUTPUT
        sys.argv = [module.__file__, "--operation", args.operation]
    elif args.job == "ai_reward":
        import fit_ai_reward_v0_2 as module
        module.OUTPUT = OUTPUT; module.CFG = CONFIG
        sys.argv = [module.__file__, "--operation", args.operation]
    elif args.job == "ai_rl":
        import train_scale_ai_rl_v0_2 as module
        module.OUTPUT = OUTPUT; module.rule.PROMPTS = 1024
        sys.argv = [module.__file__, "--operation", args.operation]
    else:
        import eval_scale_pairs_v0_2 as module
        sys.argv = [module.__file__, "--operation", args.operation, "--methods", "ai_rl"]
    job_info = {"status": "complete", "job": args.job, "operation": args.operation, "method": args.method,
                "methods": args.methods, "conditions": args.conditions,
                "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "implementation": str(Path(module.__file__).relative_to(ROOT)),
                "implementation_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                "pair_quotas": {"produce": {"number": 4000}, "judge": {"table_judge": 4000},
                                "choose": {"table_choice": 2500, "mcq": 1500},
                                "change": {"python": 2500, "redact": 1500}},
                "feedback_examples": 2048, "rule_reward_prompts": 1024}
    print("LARGER_JOB_CONFIG", json.dumps(job_info), flush=True)
    module.main()
    control = OUTPUT / "job_metadata"
    control.mkdir(parents=True, exist_ok=True)
    suffix = "_".join([args.job, args.operation or "all", args.method or "", *(args.methods or []),
                       *(args.conditions or [])]).strip("_")
    destination = control / (suffix + ".json")
    with destination.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(job_info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
