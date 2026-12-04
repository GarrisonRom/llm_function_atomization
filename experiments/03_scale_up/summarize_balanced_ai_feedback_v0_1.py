#!/usr/bin/env python3
"""Summarize diagnostic gates and any trained AI-feedback policy on dev only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/balanced_synthetic_ai_feedback_v0_1"
LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2"
PROTOCOL = ROOT / "experiments/03_scale_up/balanced_synthetic_ai_feedback_protocol_v0_1.json"
OPS = ("produce", "judge", "choose", "change")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    destination = OUTPUT / "summary_candidate_validation_v0_1.json"
    if destination.exists():
        raise FileExistsError(destination)
    result = {"status": "complete", "split": "candidate_validation", "post_hoc": True,
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["This is AI feedback, not human feedback or RLHF.",
                              "Synthetic negatives may be easier than natural errors; the judge sees source answers.",
                              "Rule agreement and reward gate do not establish rationale correctness or human preference.",
                              "Policy comparisons have the same starting adapter and input IDs but differ in information and compute.",
                              "Single seed; no KL penalty; fresh held-out tests and human review remain necessary."],
              "operations": {}}
    for op in OPS:
        judge_dir = OUTPUT / f"local_ai_judge_{op}"
        gate = load(judge_dir / "judge_gate.json")
        judge = load(judge_dir / "metrics.json")
        if gate["status"] != "complete" or judge["status"] != "complete":
            raise ValueError(f"Incomplete judgment: {op}")
        entry = {"judge_gate": gate, "judge_input_tokens": judge["input_tokens"],
                 "judge_output_tokens": judge["output_tokens"], "comparators": {}}
        for method in ("rule_rl_sft", "rule_rl"):
            metrics = load(LARGER / "evaluation" / op / method / "metrics.json")
            training = load(LARGER / "adapters" / op / method / "result.json")
            entry["comparators"][method] = {"groups": metrics["groups"], "training": training}
        reward_dir = OUTPUT / f"local_ai_reward_{op}"
        if not gate["passed"]:
            entry["policy_status"] = "not_run_judge_gate_failed"
        else:
            reward = load(reward_dir / "result.json")
            entry["reward"] = reward
            policy_path = OUTPUT / "adapters" / op / "ai_rl/result.json"
            if policy_path.exists():
                policy = load(policy_path)
                metrics = load(OUTPUT / "evaluation" / op / "ai_rl/metrics.json")
                if policy["status"] != "complete" or metrics["status"] != "complete":
                    raise ValueError(f"Incomplete AI policy or evaluation: {op}")
                entry["policy_status"] = "complete"
                entry["policy"] = policy
                entry["evaluation"] = {"groups": metrics["groups"], "model_generations": metrics["model_generations"],
                                       "input_tokens": metrics["input_tokens"], "output_tokens": metrics["output_tokens"],
                                       "wall_seconds_batched": metrics["wall_seconds_batched"]}
            else:
                marker = load(reward_dir / "rl_gate.json")
                if marker["status"] != "not_run":
                    raise ValueError(f"Missing AI policy gate: {op}")
                entry["policy_status"] = "not_run_reward_gate_failed"
                entry["reward_gate"] = marker
        result["operations"][op] = entry
    with destination.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("BALANCED_AI_SUMMARY_COMPLETE", destination, flush=True)


if __name__ == "__main__":
    main()
