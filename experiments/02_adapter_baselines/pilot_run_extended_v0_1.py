#!/usr/bin/env python3
"""Run longer-output and training-demonstration validation conditions."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "experiments/02_adapter_baselines/pilot_eval_extended_v0_1.py"
OUTPUT = "outputs/experiments/pilot_four_operations_v0_1"
JOBS = {
    "produce": ["fewshot", "sft_fewshot"],
    "judge": ["base", "base_skill", "sft", "sft_skill", "dpo", "fewshot", "sft_fewshot"],
    "choose": ["base", "base_skill", "sft", "sft_skill", "dpo", "fewshot", "sft_fewshot"],
    "change": ["fewshot", "sft_fewshot"],
}


def main() -> None:
    for operation, conditions in JOBS.items():
        command = [sys.executable, str(EVAL), "--output", OUTPUT,
                   "--operation", operation, "--conditions", *conditions]
        print("EXTENDED_RUN", " ".join(command), flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
    print("EXTENDED_VALIDATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
