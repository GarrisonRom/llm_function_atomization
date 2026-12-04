#!/usr/bin/env python3
"""Read A1 and predecessor status without modifying experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/a1_pilot_v0_1"
PRIORS = {
    "strong_ai": ROOT / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1/state.json",
    "continued_sft_dpo": ROOT / "outputs/experiments/continued_dpo_from_sft_v0_1/run_control_v0_1/state.json",
    "expanded_skill": ROOT / "outputs/experiments/expanded_skill_composition_v0_1/run_control_v0_1/state.json",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def tail_lines(path, count):
    if not path.exists():
        return []
    with path.open(encoding="utf8", errors="replace") as handle:
        from collections import deque
        return list(deque(handle, maxlen=count))


def main():
    control = OUTPUT / "run_control_v0_1"
    current = read_json(control / "state.json")
    print("A1_STATUS", json.dumps(current, ensure_ascii=False))
    for name, path in PRIORS.items():
        print("PRIOR_STATUS", name, json.dumps(read_json(path), ensure_ascii=False))
    for method in ("F0", "A1", "F1", "A1T", "F1T", "A1G"):
        result = read_json(OUTPUT / "adapters" / method / "result.json")
        metrics = read_json(OUTPUT / "evaluation" / method / "metrics.json")
        if result or metrics:
            info = {"method": method, "train": result.get("status") if result else "not_complete",
                    "evaluation": metrics.get("status") if metrics else "not_complete"}
            if result:
                info["training_seconds"] = result.get("training_seconds_excluding_model_load_and_save")
            if metrics:
                info["pair_overall"] = metrics["pair_groups"]["overall"]
            print("A1_METHOD", json.dumps(info, ensure_ascii=False))
    for method in ("BASE", "BASE_SKILL"):
        metrics = read_json(OUTPUT / "evaluation" / method / "metrics.json")
        if metrics:
            print("A1_METHOD", json.dumps({"method": method, "evaluation": metrics["status"],
                "pair_overall": metrics["pair_groups"]["overall"]}, ensure_ascii=False))
    if current and current.get("status") == "running":
        stage = current.get("stage", "")
        for line in tail_lines(control / (stage + ".log"), 3):
            print("A1_STAGE_LOG", line.rstrip())


if __name__ == "__main__":
    main()
