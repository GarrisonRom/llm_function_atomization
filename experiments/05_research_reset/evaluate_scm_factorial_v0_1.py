#!/usr/bin/env python3
"""Evaluate one factorial condition on the unchanged candidate development view."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import run_corrected_location_v0_2 as corrected

CONFIG=ROOT/'configs/training/scm_method_factorial_v0_1.json'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--condition',required=True);ap.add_argument('--seed',type=int,required=True)
    args=ap.parse_args();cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    if args.condition not in cfg['conditions'] or args.seed not in cfg['seeds']:raise ValueError('unknown condition or seed')
    name=f'{args.condition}_seed{args.seed}'
    pilot=corrected.pilot
    pilot.LOCATION=DEST
    pilot.DATA=ROOT/cfg['data_directory']
    pilot.SOURCE=pilot.DATA
    pilot.CONFIG=ROOT/cfg['location_config']
    result=json.loads((DEST/'adapters'/name/'result.json').read_text(encoding='utf8'))
    if result['intervention_config_sha256']!=pilot.common.digest(CONFIG):raise ValueError('intervention config mismatch')
    pilot.evaluate(json.loads(pilot.CONFIG.read_text(encoding='utf8')),name)


if __name__=='__main__':main()
