#!/usr/bin/env python3
"""Evaluate one frozen gradient-weighting adapter on candidate development."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import run_corrected_location_v0_2 as corrected
import evaluate_scm_reference_ppl_v0_1 as reference_ppl
import train_function_gradient_weighting_v0_2 as training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--mode', required=True, choices=('answers', 'ppl'))
    args = parser.parse_args()
    cfg = json.loads(training.CONFIG.read_text(encoding='utf8'))
    if args.condition not in cfg['conditions'] or args.seed not in cfg['seeds']:
        raise ValueError('unknown condition or seed')
    name = f'{args.condition}_seed{args.seed}'
    result = training.DEST / 'adapters' / name / 'result.json'
    trained = json.loads(result.read_text(encoding='utf8'))
    if trained['status'] != 'complete' or trained['intervention_config_sha256'] != training.sha(training.CONFIG):
        raise ValueError('training metadata mismatch')
    training.checked_inputs(cfg)
    if args.mode == 'answers':
        pilot = corrected.pilot
        pilot.LOCATION = training.DEST
        pilot.DATA = ROOT / cfg['data_directory']
        pilot.SOURCE = pilot.DATA
        pilot.CONFIG = ROOT / cfg['location_config']
        pilot.evaluate(json.loads(pilot.CONFIG.read_text(encoding='utf8')), name)
    else:
        reference_ppl.CONFIG = training.CONFIG
        reference_ppl.DEST = training.DEST
        sys.argv = [sys.argv[0], '--condition', args.condition, '--seed', str(args.seed)]
        reference_ppl.main()


if __name__ == '__main__':
    main()
