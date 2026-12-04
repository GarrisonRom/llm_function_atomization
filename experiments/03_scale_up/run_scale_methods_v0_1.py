#!/usr/bin/env python3
"""Sequentially run scaled validation experiments on one GPU, fail on error."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OPS = ("produce", "judge", "choose", "change")


def run(op, label, args):
    print("SCALE_PIPELINE_START", op, label, flush=True)
    result = subprocess.run([sys.executable, "-u", str(HERE / args[0]), *args[1:]], cwd=ROOT)
    if result.returncode:
        print("SCALE_PIPELINE_FAILED", op, label, result.returncode, flush=True)
        raise SystemExit(result.returncode)
    print("SCALE_PIPELINE_FINISHED", op, label, flush=True)


def main():
    for op in OPS:
        jobs = [
            ("evaluate_base_sft", ["eval_scale_v0_1.py", "--operation", op]),
            ("nlft_feedback", ["build_scale_nlft_feedback_v0_1.py", "--operation", op]),
            ("nlft_sft", ["train_scale_nlft_v0_1.py", "--operation", op, "--method", "nlft_matched_sft"]),
            ("nlft", ["train_scale_nlft_v0_1.py", "--operation", op, "--method", "nlft_auto"]),
            ("nlft_evaluate", ["eval_scale_pairs_v0_1.py", "--operation", op, "--methods", "nlft_matched_sft", "nlft_auto"]),
            ("pair_sft", ["train_scale_pairs_v0_1.py", "--operation", op, "--method", "pair_sft"]),
            ("pair_dpo", ["train_scale_pairs_v0_1.py", "--operation", op, "--method", "pair_dpo"]),
            ("pair_evaluate", ["eval_scale_pairs_v0_1.py", "--operation", op, "--methods", "pair_sft", "pair_dpo"]),
            ("continue_sft", ["train_scale_rule_rl_v0_1.py", "--operation", op, "--method", "rule_rl_sft"]),
            ("rule_reinforce", ["train_scale_rule_rl_v0_1.py", "--operation", op, "--method", "rule_rl"]),
            ("rule_evaluate", ["eval_scale_pairs_v0_1.py", "--operation", op, "--methods", "rule_rl_sft", "rule_rl"]),
        ]
        for label, args in jobs: run(op, label, args)
    run("all", "skill_composition", ["eval_scale_composition_v0_1.py"])
    run("all", "summarize_validation", ["summarize_scale_v0_1.py", "--split", "candidate_validation"])
    print("SCALE_VALIDATION_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__": main()
