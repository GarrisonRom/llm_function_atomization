#!/usr/bin/env python3
"""Run the frozen pilot audit and validation conditions sequentially on one GPU."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "experiments/02_adapter_baselines"
OUTPUT = "outputs/experiments/pilot_four_operations_v0_1"
JOBS = {
    "produce": ["base", "base_skill", "sft", "sft_skill"],
    "judge": ["base", "base_skill", "sft", "sft_skill", "dpo"],
    "choose": ["base", "base_skill", "sft", "sft_skill", "dpo"],
    "change": ["base", "base_skill", "sft", "sft_skill", "dpo"],
}


def run(args: list[str]) -> None:
    print("RUN", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=ROOT)


def main() -> None:
    run([sys.executable, str(SCRIPT_DIR / "pilot_audit_v0_2.py")])
    for operation, conditions in JOBS.items():
        run([sys.executable, str(SCRIPT_DIR / "pilot_eval_v0_2.py"),
             "--output", OUTPUT, "--operation", operation,
             "--conditions", *conditions])
    print("PILOT_VALIDATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
