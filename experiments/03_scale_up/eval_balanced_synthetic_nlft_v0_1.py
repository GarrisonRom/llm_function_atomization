#!/usr/bin/env python3
"""Evaluate one balanced synthetic-NLFT adapter on unchanged validation IDs."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_v0_1 as evaluation
import eval_scale_pairs_v0_1 as runner

evaluation.CONFIG = root / "configs/training/scale_four_operations_v0_2.json"
evaluation.OUTPUT = root / "outputs/experiments/balanced_synthetic_nlft_v0_1"
runner.main()
