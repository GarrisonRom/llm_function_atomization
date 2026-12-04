#!/usr/bin/env python3
"""Summarize 8B-judged policy results against 1.7B policy comparators."""
from pathlib import Path

import summarize_balanced_ai_feedback_v0_1 as summary

root = Path(__file__).resolve().parents[2]
summary.OUTPUT = root / "outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1"
summary.PROTOCOL = root / "experiments/03_scale_up/strong_ai_feedback_protocol_v0_1.json"
summary.main()
