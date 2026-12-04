#!/usr/bin/env python3
"""Capture real SFT token gradients for the explicitly small natural pilot."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_sft_online_gradients_pilot_v0_1.json'
NATURAL = ROOT / 'experiments/10_online_sft_token_gradients/train_natural_sft_capture_v0_1.py'
CORE = ROOT / 'experiments/10_online_sft_token_gradients/train_and_capture.py'


def main():
    spec = importlib.util.spec_from_file_location('natural_capture', NATURAL)
    natural = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(natural)
    core_spec = importlib.util.spec_from_file_location('original_sft_capture', CORE)
    core = importlib.util.module_from_spec(core_spec)
    core_spec.loader.exec_module(core)

    def load_pilot(cfg):
        bundles, provenance = natural.load_unmatched_bundles(cfg)
        provenance['pilot_launch_wrapper_sha256'] = natural.sha_file(Path(__file__))
        return bundles, provenance

    core.CONFIG = CONFIG
    core.load_groups = load_pilot
    core.main()


if __name__ == '__main__':
    main()
