#!/usr/bin/env python3
"""Match a no-backprop direction against a separately tuned random direction."""
from collections import defaultdict
from pathlib import Path
import argparse
import importlib.util
import json
import math
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'
spec = importlib.util.spec_from_file_location('span_discovery_random', Path(__file__).with_name('discover.py'))
discover = importlib.util.module_from_spec(spec)
spec.loader.exec_module(discover)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op = args.operation
    if op not in cfg['operations']:
        raise ValueError('invalid operation')
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    if plan['config_sha256'] != discover.sha(CONFIG):
        raise ValueError('plan config changed')
    fwd_path = run / 'forward_only_self_tuned' / op / 'tune_and_likelihood/summary.json'
    fwd = json.loads(fwd_path.read_text(encoding='utf8'))
    if fwd.get('status') != 'complete_exploratory' or fwd['plan_sha256'] != discover.sha(run / 'plan.json'):
        raise ValueError('invalid forward tuning result')
    dest = run / 'forward_random_control' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    start = time.monotonic()
    try:
        torch.set_grad_enabled(False)
        model, named, coords, size = discover.make_model(cfg)
        torch.cuda.set_per_process_memory_fraction(min(cfg['gpu_max_memory_fraction'], .20))
        for p in model.parameters():
            p.requires_grad_(False)
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator(device='cuda').manual_seed(cfg['seed'] + cfg['operations'].index(op))
        direction, _ = discover.unit(torch.randn(size, device='cuda', generator=generator))
        tuning = discover.load_rows(cfg, plan, op, 'tuning')
        rows = discover.load_rows(cfg, plan, op, 'evaluation')
        grid = []
        for radius in cfg['radius_grid_l2']:
            discover.apply(named, coords, float(radius) * direction)
            loss = discover.mean_loss(model, tuning, 'whole')
            grid.append({'radius': float(radius), 'mean_full_answer_nll': loss})
            print('RANDOM_CONTROL_TUNE_PROGRESS', op, radius, loss, flush=True)
        best = min(grid, key=lambda x:(x['mean_full_answer_nll'], x['radius']))
        conditions = [('same_radius_as_forward', float(fwd['selected_radius_l2'])),
                      ('random_self_tuned', float(best['radius']))]
        values = {}
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as output, torch.inference_mode():
            for condition, radius in conditions:
                discover.apply(named, coords, radius * direction)
                values[condition] = {}
                for index, row in enumerate(rows):
                    loss = float(discover.losses(model, row, ['whole'])['whole'])
                    if not math.isfinite(loss):
                        raise ValueError('non-finite control loss')
                    item = {'condition':condition, 'sample_id':row['sample_id'], 'task_family':row['task_family'],
                            'full_answer_nll':loss}
                    values[condition][row['sample_id']] = loss
                    output.write(json.dumps(item, ensure_ascii=False, separators=(',', ':'))+'\n')
                    if (index+1) % 150 == 0:
                        print('RANDOM_CONTROL_EVAL_PROGRESS', op, condition, index+1, '/', len(rows), flush=True)
        fwd_values = {}
        with (fwd_path.parent / 'per_sample.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                item = json.loads(line)
                fwd_values[item['sample_id']] = item['full_answer_nll']
        if set(fwd_values) != set(values['same_radius_as_forward']):
            raise ValueError('forward and random evaluation samples differ')
        comparison = {}
        for condition, samples in values.items():
            diffs = np.asarray([samples[k] - fwd_values[k] for k in sorted(samples)], dtype=np.float64)
            comparison[condition] = {'n':len(diffs), 'mean_random_minus_forward_nll':float(diffs.mean()),
                                     'median_random_minus_forward_nll':float(np.median(diffs)),
                                     'random_lower_nll':int((diffs < -1e-6).sum()),
                                     'forward_lower_nll':int((diffs > 1e-6).sum())}
        report = {'status':'complete_exploratory', 'operation':op, 'tuning_samples':len(tuning),
                  'evaluation_samples':len(rows), 'forward_selected_radius':fwd['selected_radius_l2'],
                  'random_selected_radius':best['radius'], 'random_radius_search':grid, 'comparison':comparison,
                  'backward_calls':0, 'tuning_forward_passes':len(tuning)*len(grid),
                  'evaluation_forward_passes':2*len(rows), 'elapsed_seconds':round(time.monotonic()-start, 2),
                  'peak_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'gpu_memory_fraction_limit':min(cfg['gpu_max_memory_fraction'], .20),
                  'plan_sha256':discover.sha(run / 'plan.json'), 'forward_tuning_sha256':discover.sha(fwd_path),
                  'per_sample_sha256':discover.sha(dest / 'per_sample.jsonl'),
                  'limitations':['One random direction per operation is an exploratory null control.',
                                 'Teacher-forced candidate-reference NLL is not task accuracy.',
                                 'Radius tuning and held-out material use known task families and formats.']}
        discover.write_json(dest / 'summary.json', report)
        print('RANDOM_CONTROL_COMPLETE', op, json.dumps(comparison), flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status':'failed_or_interrupted', 'type':type(exc).__name__,
                                                   'message':str(exc), 'traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
