#!/usr/bin/env python3
"""Tune a span gradient direction's own radius and evaluate held-out outputs.

This keeps the discovered direction fixed. All radius selection uses the
separate tuning partition, including the zero-update option. This is not a
gradient-free discovery method: the saved direction came from backpropagation.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import importlib.util
import json
import math
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


discover = module('independent_span_discover', Path(__file__).with_name('discover.py'))
core = module('independent_span_core', ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py')
evaluator = module('independent_span_evaluator', ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py')


def setup(cfg, plan, run, op):
    initial = ROOT / cfg['initial_adapter'] / 'adapter_model.safetensors'
    if discover.sha(initial) != plan['initial_adapter_sha256']:
        raise ValueError('initial adapter differs from recorded experiment plan')
    folder = run / 'discovery' / op
    metadata = json.loads((folder / 'result.json').read_text(encoding='utf8'))
    coords_file, directions_file = folder / 'coordinates.json', folder / 'directions.npz'
    if (metadata.get('status') != 'complete' or metadata['plan_sha256'] != discover.sha(run / 'plan.json')
            or metadata['coordinates_sha256'] != discover.sha(coords_file)
            or metadata['directions_sha256'] != discover.sha(directions_file)
            or metadata['primary_role'] != cfg['primary_role'][op]):
        raise ValueError('span direction provenance mismatch')
    model, named, coords, size = discover.make_model(cfg)
    torch.cuda.set_per_process_memory_fraction(min(cfg['gpu_max_memory_fraction'], .24))
    for p in model.parameters():
        p.requires_grad_(False)
    if coords != json.loads(coords_file.read_text(encoding='utf8')):
        raise ValueError('span direction coordinates mismatch')
    with np.load(directions_file) as data:
        vector = torch.from_numpy(data[cfg['primary_role'][op]].copy()).cuda()
    norm = float(torch.linalg.vector_norm(vector))
    if vector.numel() != size or not math.isclose(norm, 1., rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError('span direction must be a unit vector in the recorded coordinates')
    return model, named, coords, size, vector, metadata


def measurement(model, row, role):
    requested = ['whole'] + ([role] if role in row['tokenized']['target_roles'] else [])
    values = discover.losses(model, row, requested)
    full, span = float(values['whole']), float(values[role]) if role in values else None
    if not math.isfinite(full) or (span is not None and not math.isfinite(span)):
        raise ValueError('non-finite reference likelihood')
    return full, span


def tune(cfg, plan, run, op):
    dest = run / 'independent_span_radius_v0_1' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    start = time.monotonic()
    try:
        tuning = discover.load_rows(cfg, plan, op, 'tuning')
        evaluation = discover.load_rows(cfg, plan, op, 'evaluation')
        role = cfg['primary_role'][op]
        source_dir = run / 'reference_likelihood' / op
        source = json.loads((source_dir / 'summary.json').read_text(encoding='utf8'))
        if (source.get('status') != 'complete_exploratory' or source['plan_sha256'] != discover.sha(run / 'plan.json')
                or source['per_sample_sha256'] != discover.sha(source_dir / 'per_sample.jsonl')):
            raise ValueError('base likelihood provenance mismatch')
        baseline = {}
        with (source_dir / 'per_sample.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['condition'] == 'base':
                    if row['sample_id'] in baseline:
                        raise ValueError('duplicate base likelihood')
                    baseline[row['sample_id']] = row
        if set(baseline) != {row['sample_id'] for row in evaluation}:
            raise ValueError('base likelihood sample IDs differ')
        model, named, coords, size, direction, metadata = setup(cfg, plan, run, op)
        torch.cuda.reset_peak_memory_stats()
        grid = []
        with (dest / 'tuning_samples.jsonl').open('x', encoding='utf8', newline='\n') as stream, torch.inference_mode():
            for radius in cfg['radius_grid_l2']:
                discover.apply(named, coords, float(radius) * direction)
                full_values, span_values = [], []
                for row in tuning:
                    full, span = measurement(model, row, role)
                    full_values.append(full)
                    if span is not None:
                        span_values.append(span)
                    stream.write(json.dumps({'sample_id': row['sample_id'], 'family': row['task_family'],
                                             'radius_l2': radius, 'full_answer_nll': full,
                                             'primary_span_nll': span}, separators=(',', ':'))+'\n')
                if not span_values:
                    raise ValueError('no tuning samples have the primary span')
                result = {'radius_l2': float(radius), 'n_full': len(full_values), 'n_span': len(span_values),
                          'mean_full_answer_nll': float(np.mean(full_values)),
                          'mean_primary_span_nll': float(np.mean(span_values))}
                grid.append(result)
                print('SPAN_INDEPENDENT_RADIUS', op, json.dumps(result), flush=True)
        if len({item['n_span'] for item in grid}) != 1:
            raise ValueError('span coverage changed across radii')
        selections = {
            'primary_self_full': min(grid, key=lambda row: (row['mean_full_answer_nll'], row['radius_l2']))['radius_l2'],
            'primary_self_span': min(grid, key=lambda row: (row['mean_primary_span_nll'], row['radius_l2']))['radius_l2'],
        }
        buckets = defaultdict(list)
        with (dest / 'evaluation_samples.jsonl').open('x', encoding='utf8', newline='\n') as stream, torch.inference_mode():
            for condition, radius in selections.items():
                discover.apply(named, coords, radius * direction)
                for row in evaluation:
                    full, span = measurement(model, row, role)
                    base = baseline[row['sample_id']]
                    record = {'sample_id': row['sample_id'], 'family': row['task_family'], 'condition': condition,
                              'radius_l2': radius, 'full_answer_nll': full, 'primary_span_nll': span,
                              'base_full_answer_nll': base['full_answer_nll'], 'base_primary_span_nll': base['primary_span_nll']}
                    stream.write(json.dumps(record, separators=(',', ':'))+'\n')
                    for metric, value, old in (('full_answer_nll', full, base['full_answer_nll']),
                                               ('primary_span_nll', span, base['primary_span_nll'])):
                        if (value is None) != (old is None):
                            raise ValueError('span coverage differs from recorded baseline')
                        if value is not None:
                            buckets[(condition, 'overall', metric)].append((value, old))
                            buckets[(condition, row['task_family'], metric)].append((value, old))
                print('SPAN_INDEPENDENT_EVALUATED', op, condition, radius, len(evaluation), flush=True)
        summaries = {}
        for (condition, family, metric), pairs in buckets.items():
            current = np.asarray([p[0] for p in pairs], dtype=np.float64)
            old = np.asarray([p[1] for p in pairs], dtype=np.float64)
            difference = current - old
            summaries.setdefault(condition, {}).setdefault(family, {})[metric] = {
                'n': len(pairs), 'mean_nll': float(current.mean()), 'mean_base_nll': float(old.mean()),
                'mean_delta': float(difference.mean()), 'lower': int((difference < -1e-6).sum()),
                'higher': int((difference > 1e-6).sum()), 'approximately_equal': int((abs(difference) <= 1e-6).sum())}
        discover.apply(named, coords, torch.zeros(size, device='cuda'))
        if any(torch.count_nonzero(p).item() for _, p in named):
            raise ValueError('failed to restore initial adapter B')
        report = {'status': 'complete_exploratory', 'operation': op, 'primary_role': role,
                  'direction_found_with_backpropagation': True, 'selected_radii_l2': selections,
                  'radius_grid': grid, 'tuning_samples': len(tuning), 'evaluation_samples': len(evaluation),
                  'tuning_span_coverage': grid[0]['n_span'], 'evaluation_summaries': summaries,
                  'shared_whole_radius_l2': metadata['selected_radius_l2'],
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'elapsed_seconds': round(time.monotonic()-start, 2),
                  'plan_sha256': discover.sha(run/'plan.json'), 'directions_sha256': metadata['directions_sha256'],
                  'source_base_likelihood_sha256': source['per_sample_sha256'],
                  'tuning_samples_sha256': discover.sha(dest/'tuning_samples.jsonl'),
                  'evaluation_samples_sha256': discover.sha(dest/'evaluation_samples.jsonl'),
                  'script_sha256': discover.sha(Path(__file__)),
                  'limitations': ['Tuning and evaluation use candidate references and automatically marked spans.',
                                  'Full-answer and span NLL measure reference probability, not generation accuracy.',
                                  'The evaluation partition retains familiar families and templates.']}
        discover.write_json(dest/'summary.json', report)
        print('SPAN_INDEPENDENT_TUNE_COMPLETE', op, json.dumps(selections), flush=True)
    except BaseException as exc:
        discover.write_json(dest/'failure.json', {'status':'failed_or_interrupted', 'type':type(exc).__name__,
                                                 'message':str(exc), 'traceback':traceback.format_exc()})
        raise


def generate(cfg, plan, run, op, condition, offset, count):
    if condition not in ('primary_self_full', 'primary_self_span'):
        raise ValueError('unknown independently tuned span condition')
    if offset < 0 or count < 1 or offset + count > cfg['evaluation_pairs_per_family']:
        raise ValueError('invalid evaluation slice')
    tune_dir = run / 'independent_span_radius_v0_1' / op
    tuned = json.loads((tune_dir/'summary.json').read_text(encoding='utf8'))
    if (tuned.get('status') != 'complete_exploratory' or tuned['plan_sha256'] != discover.sha(run/'plan.json')
            or tuned['evaluation_samples_sha256'] != discover.sha(tune_dir/'evaluation_samples.jsonl')):
        raise ValueError('independent tuning provenance mismatch')
    allowed = {p for family in cfg['families'] for p in plan['pairs']['evaluation'][family][offset:offset+count]}
    rows = [row for row in discover.load_rows(cfg, plan, op, 'evaluation') if row['pair_id'] in allowed]
    if len(rows) != 5*count:
        raise ValueError('evaluation slice mismatch')
    phase = f'offset_{offset:03d}_count_{count:03d}'
    dest = run/'evaluation'/op/phase/condition
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    start = time.monotonic()
    try:
        model, named, coords, _, vector, metadata = setup(cfg, plan, run, op)
        if metadata['directions_sha256'] != tuned['directions_sha256']:
            raise ValueError('direction changed after tuning')
        radius = tuned['selected_radii_l2'][condition]
        discover.apply(named, coords, radius * vector)
        tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model'], local_files_only=True, padding_side='left')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        rows = sorted(rows, key=lambda row:(row['task_family'], len(row['tokenized']['input_ids']), row['sample_id']))
        metrics, total_seconds, calls = defaultdict(Counter), 0., 0
        predpath, scorepath = dest/'predictions.jsonl', dest/'scores.jsonl'
        with predpath.open('x', encoding='utf8', newline='\n') as pred, scorepath.open('x', encoding='utf8', newline='\n') as score:
            for offset_in_rows in range(0, len(rows), cfg['generation_batch_size']):
                batch = rows[offset_in_rows:offset_in_rows+cfg['generation_batch_size']]
                messages = []
                for row in batch:
                    prompt = [{'role':'user', 'content':row['prompt']}]
                    ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    if list(ids) != row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]:
                        raise ValueError('prompt tokenization mismatch')
                    messages.append(prompt)
                answers, elapsed = core.generate(model, tokenizer, messages, cfg['generation_max_new_tokens'])
                total_seconds += elapsed
                for row, answer in zip(batch, answers, strict=True):
                    prediction = {'sample_id':row['sample_id'], 'response':answer['text'],
                                  'calls':[{k:v for k,v in answer.items() if k != 'text'}]}
                    scored = evaluator.evaluate(row, answer['text'])
                    pred.write(json.dumps(prediction, ensure_ascii=False, separators=(',', ':'))+'\n')
                    score.write(json.dumps(scored, ensure_ascii=False, separators=(',', ':'))+'\n')
                    for name, value in scored['metrics'].items():
                        metrics[(row['task_family'],name)]['match' if value is True else 'not_match' if value is False else 'unavailable'] += 1
                    calls += 1
                pred.flush(); score.flush()
                if calls % 50 == 0 or calls == len(rows):
                    print('SPAN_INDEPENDENT_GENERATION', op, condition, phase, calls, '/', len(rows), flush=True)
        report = {'status':'complete_exploratory_slice', 'operation':op, 'condition':condition,
                  'phase':phase, 'samples':len(rows), 'radius_l2':radius,
                  'metrics_by_family':{family:{name:dict(value) for (fam,name),value in metrics.items() if fam == family}
                                       for family in cfg['families']},
                  'generation_seconds_batched':round(total_seconds,2), 'elapsed_seconds':round(time.monotonic()-start,2),
                  'plan_sha256':discover.sha(run/'plan.json'), 'tune_sha256':discover.sha(tune_dir/'summary.json'),
                  'predictions_sha256':discover.sha(predpath), 'scores_sha256':discover.sha(scorepath),
                  'script_sha256':discover.sha(Path(__file__)),
                  'limitations':['The direction was discovered with backpropagation.',
                                 'References and span labels are not fully reviewed.',
                                 'Known development families and templates are used.']}
        discover.write_json(dest/'summary.json', report)
        print('SPAN_INDEPENDENT_GENERATION_COMPLETE', op, condition, phase, calls, flush=True)
    except BaseException as exc:
        discover.write_json(dest/'failure.json', {'status':'failed_or_interrupted', 'type':type(exc).__name__,
                                                 'message':str(exc), 'traceback':traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--stage', choices=('tune','generate'), required=True)
    parser.add_argument('--condition', choices=('primary_self_full','primary_self_span'))
    parser.add_argument('--offset-per-family', type=int, default=0)
    parser.add_argument('--count-per-family', type=int, default=90)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('invalid operation')
    run = ROOT/cfg['run_directory']
    plan = json.loads((run/'plan.json').read_text(encoding='utf8'))
    if plan.get('status') != 'complete' or plan['config_sha256'] != discover.sha(CONFIG):
        raise ValueError('invalid plan')
    torch.set_grad_enabled(False)
    if args.stage == 'tune':
        tune(cfg, plan, run, args.operation)
    else:
        generate(cfg, plan, run, args.operation, args.condition, args.offset_per_family, args.count_per_family)


if __name__ == '__main__':
    main()
