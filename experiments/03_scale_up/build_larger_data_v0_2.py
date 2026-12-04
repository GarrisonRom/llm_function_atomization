#!/usr/bin/env python3
"""Build an independently versioned larger view using the existing selector."""
from pathlib import Path

import build_scale_data_v0_1 as build

ROOT = Path(__file__).resolve().parents[2]
build.CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
build.DEST = ROOT / "outputs/experiments/scale_four_operations_v0_2/data"

if __name__ == "__main__":
    build.main()
