#!/usr/bin/env python3
"""Run the corrected location pilot sequentially and stop on failure."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import supervise_lora_location_pilot_v0_1 as supervisor

supervisor.RUN=ROOT/'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/run_control'
supervisor.SCRIPT=ROOT/'experiments/05_research_reset/run_corrected_location_v0_2.py'
if __name__=='__main__': sys.exit(supervisor.main())
