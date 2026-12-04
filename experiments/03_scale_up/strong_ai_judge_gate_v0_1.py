#!/usr/bin/env python3
"""Apply the unchanged synthetic-judge diagnostic gate to 8B judgments."""
from pathlib import Path

import balanced_ai_judge_gate_v0_1 as gate

root = Path(__file__).resolve().parents[2]
gate.OUTPUT = root / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1"
gate.PROTOCOL = root / "experiments/03_scale_up/strong_ai_feedback_protocol_v0_1.json"
gate.main()
