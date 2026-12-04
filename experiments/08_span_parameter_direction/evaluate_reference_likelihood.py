#!/usr/bin/env python3
"""Paired, held-out reference likelihoods for direct parameter interventions."""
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
spec = importlib.util.spec_from_file_location('span_discovery', Path(__file__).with_name('discover.py'))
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
    if plan.get('status') != 'complete' or plan['config_sha256'] != discover.sha(CONFIG):
        raise ValueError('invalid plan')
    rows = discover.load_rows(cfg, plan, op, 'evaluation')
    dest = run / 'reference_likelihood' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        model, named, coords, size = discover.make_model(cfg)
        # This evaluation can share the GPU with one generation process.
        torch.cuda.set_per_process_memory_fraction(min(cfg['gpu_max_memory_fraction'], .24))
        torch.cuda.reset_peak_memory_stats()
        own = json.loads((run / 'discovery' / op / 'result.json').read_text(encoding='utf8'))
        radius = float(own['selected_radius_l2'])
        primary = cfg['primary_role'][op]
        other = cfg['operations'][(cfg['operations'].index(op) + 1) % len(cfg['operations'])]
        conditions = [('base', None, None), ('primary', op, primary), ('whole', op, 'whole'),
                      ('random', op, 'random'), ('forward_only', op, 'forward_only'),
                      ('other_function', other, cfg['primary_role'][other])]
        conditions.extend((role, op, role) for role in cfg['extra_roles'][op])
        values_by_condition = {}
        condition_times = {}
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as output:
            for condition, source_op, role in conditions:
                cond_started = time.monotonic()
                if source_op is None:
                    vector = torch.zeros(size, device='cuda')
                else:
                    folder = run / 'discovery' / source_op
                    metadata = json.loads((folder / 'result.json').read_text(encoding='utf8'))
                    coord_file, data_file = folder / 'coordinates.json', folder / 'directions.npz'
                    if (metadata['status'] != 'complete' or metadata['plan_sha256'] != discover.sha(run / 'plan.json')
                            or metadata['coordinates_sha256'] != discover.sha(coord_file)
                            or metadata['directions_sha256'] != discover.sha(data_file)
                            or json.loads(coord_file.read_text(encoding='utf8')) != coords):
                        raise ValueError('direction provenance or coordinates mismatch')
                    with np.load(data_file) as source:
                        if role not in source:
                            raise ValueError('missing direction role')
                        vector = torch.from_numpy(source[role].copy()).cuda()
                    norm = float(torch.linalg.vector_norm(vector))
                    if not math.isclose(norm, 1., rel_tol=1e-4, abs_tol=1e-4):
                        raise ValueError('non-unit direction')
                    vector = radius * vector
                discover.apply(named, coords, vector)
                measured = {}
                with torch.inference_mode():
                    for index, row in enumerate(rows):
                        requested = ['whole'] + ([primary] if primary in row['tokenized']['target_roles'] else [])
                        loss = discover.losses(model, row, requested)
                        vals = {key: float(value) for key, value in loss.items()}
                        if any(not math.isfinite(v) for v in vals.values()):
                            raise ValueError('non-finite likelihood')
                        record = {'sample_id': row['sample_id'], 'pair_id': row['pair_id'],
                                  'task_family': row['task_family'], 'condition': condition,
                                  'full_answer_nll': vals['whole'], 'primary_span_nll': vals.get(primary)}
                        output.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                        measured[row['sample_id']] = record
                        if (index + 1) % 150 == 0:
                            print('LIKELIHOOD_PROGRESS', op, condition, index + 1, '/', len(rows), flush=True)
                output.flush()
                values_by_condition[condition] = measured
                condition_times[condition] = round(time.monotonic() - cond_started, 2)
                print('LIKELIHOOD_CONDITION_COMPLETE', op, condition, condition_times[condition], flush=True)
        baseline = values_by_condition['base']
        summary = {}
        for condition, measured in values_by_condition.items():
            buckets = defaultdict(list)
            for sample_id, item in measured.items():
                base = baseline[sample_id]
                buckets[(item['task_family'], 'full_answer_nll')].append((item['full_answer_nll'], base['full_answer_nll']))
                if item['primary_span_nll'] is not None:
                    buckets[(item['task_family'], 'primary_span_nll')].append((item['primary_span_nll'], base['primary_span_nll']))
            summary[condition] = {}
            for (family, key), pairs in buckets.items():
                current = np.asarray([x[0] for x in pairs], dtype=np.float64)
                base = np.asarray([x[1] for x in pairs], dtype=np.float64)
                delta = current - base
                summary[condition].setdefault(family, {})[key] = {
                    'n': len(current), 'mean_nll': float(current.mean()), 'mean_nll_change_vs_base': float(delta.mean()),
                    'median_nll_change_vs_base': float(np.median(delta)),
                    'lower_than_base': int((delta < -1e-6).sum()), 'higher_than_base': int((delta > 1e-6).sum()),
                    'approximately_equal_to_base': int((abs(delta) <= 1e-6).sum())}
        discover.apply(named, coords, torch.zeros(size, device='cuda'))
        if any(torch.count_nonzero(p).item() for _, p in named):
            raise ValueError('initial parameters not restored')
        report = {'status': 'complete_exploratory', 'operation': op, 'primary_role': primary,
                  'samples_per_condition': len(rows), 'primary_span_coverage': sum(primary in r['tokenized']['target_roles'] for r in rows),
                  'selected_radius_l2': radius, 'conditions': [x[0] for x in conditions], 'metrics_by_condition_and_family': summary,
                  'condition_seconds': condition_times, 'elapsed_seconds': round(time.monotonic()-started, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'gpu_memory_fraction_limit': min(cfg['gpu_max_memory_fraction'], .24),
                  'plan_sha256': discover.sha(run / 'plan.json'), 'per_sample_sha256': discover.sha(dest / 'per_sample.jsonl'),
                  'script_sha256': discover.sha(Path(__file__)),
                  'limitations': ['Candidate references and span labels are not fully human reviewed.',
                                  'Teacher-forced NLL reflects probability of a particular reference, not task accuracy or human likeness.',
                                  'Development data retain known task families and templates.',
                                  'Change primary coverage excludes cross-boundary tokens.']}
        discover.write_json(dest / 'summary.json', report)
        print('LIKELIHOOD_COMPLETE', op, report['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                  'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
