#!/usr/bin/env python3
"""Reuse the recorded-gradient Gram extractor with a natural pilot configuration."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_gradient_span_pilot_v0_1.json'
SOURCE = ROOT / 'experiments/10_online_sft_token_gradients/extract_gradient_span_features.py'

if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('span_features', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG = CONFIG
    module.main()
