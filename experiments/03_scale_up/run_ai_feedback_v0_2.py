#!/usr/bin/env python3
"""Sequential AI-judgment, reward-fit, gated policy and validation runs."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")


def run(op, script, done, *extra):
    if done.exists():
        value = json.loads(done.read_text(encoding="utf8"))
        if value.get("status") not in ("complete", "insufficient_data", "not_run"):
            raise ValueError(f"Incomplete existing result: {done}")
        print("AI_FEEDBACK_REUSE", op, script, value["status"], flush=True)
        return
    print("AI_FEEDBACK_START", op, script, flush=True)
    command = [sys.executable, "-u", str(HERE / script), "--operation", op, *extra]
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode:
        print("AI_FEEDBACK_FAILED", op, script, completed.returncode, flush=True)
        raise SystemExit(completed.returncode)
    if not done.exists():
        raise RuntimeError(f"Expected result missing: {done}")
    print("AI_FEEDBACK_FINISHED", op, script, flush=True)


def main():
    for op in OPS:
        judge = OUTPUT / f"local_ai_judge_{op}/metrics.json"
        reward = OUTPUT / f"local_ai_reward_{op}/result.json"
        gate = OUTPUT / f"local_ai_reward_{op}/rl_gate.json"
        policy = OUTPUT / f"adapters/{op}/ai_rl/result.json"
        evaluation = OUTPUT / f"evaluation/{op}/ai_rl/metrics.json"
        run(op, "audit_local_llm_judge_v0_2.py", judge)
        run(op, "fit_ai_reward_v0_2.py", reward)
        # The policy script writes either a completed result or an explicit gate.
        if not policy.exists() and not gate.exists():
            subprocess.run([sys.executable, "-u", str(HERE / "train_scale_ai_rl_v0_2.py"),
                            "--operation", op], cwd=ROOT, check=True)
        if policy.exists():
            if json.loads(policy.read_text(encoding="utf8"))["status"] != "complete":
                raise ValueError(f"Incomplete policy: {policy}")
            run(op, "eval_scale_pairs_v0_2.py", evaluation, "--methods", "ai_rl")
        elif not gate.exists() or json.loads(gate.read_text(encoding="utf8"))["status"] != "not_run":
            raise ValueError(f"AI training neither completed nor recorded a failed gate: {op}")
        else:
            print("AI_FEEDBACK_SKIPPED", op, "diagnostic gate not met", flush=True)
    print("AI_FEEDBACK_ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
