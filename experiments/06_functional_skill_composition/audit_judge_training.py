#!/usr/bin/env python3
"""Audit the corrected Judge run using the original telemetry checks."""
import importlib.util
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
path = root / 'experiments/05_research_reset/matched_training_v1_1/audit_training_telemetry.py'
spec = importlib.util.spec_from_file_location('ordinary_telemetry_audit', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.CONFIG = root / 'configs/training/functional_skill_composition_v0_1.json'
sys.argv = [str(path), '--operation', 'judge']
module.main()
