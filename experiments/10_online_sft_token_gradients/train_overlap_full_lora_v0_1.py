#!/usr/bin/env python3
"""Run ordinary SFT and record every trainable Q/V LoRA token gradient."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_sft_capture_v0_1.json'
NATURAL = ROOT / 'experiments/10_online_sft_token_gradients/train_natural_sft_capture_v0_1.py'
CORE = ROOT / 'experiments/10_online_sft_token_gradients/train_and_capture.py'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    natural = load_module('natural_capture', NATURAL)
    core = load_module('online_sft_capture', CORE)

    def load_bundles(cfg):
        bundles, provenance = natural.load_unmatched_bundles(cfg)
        provenance['full_lora_wrapper_sha256'] = natural.sha_file(Path(__file__))
        return bundles, provenance

    core.CONFIG = CONFIG
    core.load_groups = load_bundles
    core.main()


if __name__ == '__main__':
    main()
