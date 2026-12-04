#!/usr/bin/env python3
"""Choose a forward-only direction's own step without ever backpropagating."""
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
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


discover = module('span_discovery_forward', Path(__file__).with_name('discover.py'))
core = module('span_core_forward', ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py')
evaluator = module('span_evaluator_forward', ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py')


def setup(cfg, plan, run, op):
    folder = run / 'forward_only_self_tuned' / op / 'direction'
    result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
    direction_file, coord_file = folder / 'directions.npz', folder / 'coordinates.json'
    if (result.get('status') != 'complete' or result['plan_sha256'] != discover.sha(run / 'plan.json')
            or result['directions_sha256'] != discover.sha(direction_file)
            or result['coordinates_sha256'] != discover.sha(coord_file)):
        raise ValueError('forward direction provenance mismatch')
    model, named, coords, size = discover.make_model(cfg)
    torch.cuda.set_per_process_memory_fraction(min(cfg['gpu_max_memory_fraction'], .24))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if coords != json.loads(coord_file.read_text(encoding='utf8')):
        raise ValueError('coordinate mismatch')
    with np.load(direction_file) as source:
        direction = torch.from_numpy(source['forward_only'].copy()).cuda()
    if direction.numel() != size or not math.isclose(float(torch.linalg.vector_norm(direction)), 1., rel_tol=1e-4):
        raise ValueError('invalid forward-only direction')
    return model, named, coords, direction, result


def forward_discover(cfg, plan, run, op):
    dest = run / 'forward_only_self_tuned' / op / 'direction'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        rows = discover.load_rows(cfg, plan, op, 'discovery')
        model, named, coords, size = discover.make_model(cfg)
        torch.cuda.set_per_process_memory_fraction(min(cfg['gpu_max_memory_fraction'], .24))
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        discover.write_json(dest / 'coordinates.json', coords)
        generator = torch.Generator(device='cuda').manual_seed(cfg['seed'] + cfg['operations'].index(op))
        # Reuse the same random stream as the matched-radius control, but do not
        # compute or read any gradient-based direction.
        torch.randn(size, device='cuda', generator=generator)
        estimate = torch.zeros(size, dtype=torch.float32, device='cuda')
        eps = float(cfg['finite_difference_epsilon_l2'])
        primary = cfg['primary_role'][op]
        probes = []
        for index in range(cfg['random_projection_count']):
            z, _ = discover.unit(torch.randn(size, device='cuda', generator=generator))
            discover.apply(named, coords, eps * z)
            plus = discover.mean_loss(model, rows, primary)
            discover.apply(named, coords, -eps * z)
            minus = discover.mean_loss(model, rows, primary)
            derivative = (plus-minus)/(2*eps)
            estimate += derivative * z
            probes.append({'index': index, 'plus': plus, 'minus': minus, 'directional_derivative': derivative})
            print('PURE_FORWARD_DISCOVERY_PROGRESS', op, index+1, '/', cfg['random_projection_count'], flush=True)
        direction, estimate_norm = discover.unit(-estimate / len(probes))
        discover.apply(named, coords, torch.zeros(size, device='cuda'))
        with (dest / 'directions.npz').open('xb') as stream:
            np.savez_compressed(stream, forward_only=direction.cpu().numpy().astype(np.float32))
        report = {'status': 'complete', 'operation': op, 'primary_role': primary,
                  'samples': len(rows), 'random_probes': len(probes), 'probes': probes,
                  'forward_only_forward_passes': 2*len(probes)*len(rows), 'backward_calls': 0,
                  'estimate_l2': estimate_norm, 'elapsed_seconds': round(time.monotonic()-started, 2),
                  'plan_sha256': discover.sha(run / 'plan.json'), 'coordinates_sha256': discover.sha(dest / 'coordinates.json'),
                  'directions_sha256': discover.sha(dest / 'directions.npz'),
                  'script_sha256': discover.sha(Path(__file__))}
        discover.write_json(dest / 'result.json', report)
        print('PURE_FORWARD_DISCOVERY_COMPLETE', op, report['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                   'message': str(exc), 'traceback': traceback.format_exc()})
        raise


def tune(cfg, plan, run, op):
    dest = run / 'forward_only_self_tuned' / op / 'tune_and_likelihood'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        model, named, coords, direction, source = setup(cfg, plan, run, op)
        tune_rows = discover.load_rows(cfg, plan, op, 'tuning')
        evaluation = discover.load_rows(cfg, plan, op, 'evaluation')
        grid = []
        for radius in cfg['radius_grid_l2']:
            discover.apply(named, coords, float(radius) * direction)
            nll = discover.mean_loss(model, tune_rows, 'whole')
            grid.append({'radius': float(radius), 'mean_full_answer_nll': nll})
            print('FORWARD_SELF_TUNE_PROGRESS', op, radius, nll, flush=True)
        best = min(grid, key=lambda item: (item['mean_full_answer_nll'], item['radius']))
        discover.apply(named, coords, best['radius'] * direction)
        primary = cfg['primary_role'][op]
        by_family = defaultdict(list)
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as output, torch.inference_mode():
            for index, row in enumerate(evaluation):
                roles = ['whole'] + ([primary] if primary in row['tokenized']['target_roles'] else [])
                losses = discover.losses(model, row, roles)
                record = {'sample_id': row['sample_id'], 'task_family': row['task_family'],
                          'full_answer_nll': float(losses['whole']),
                          'primary_span_nll': float(losses[primary]) if primary in losses else None}
                if not math.isfinite(record['full_answer_nll']):
                    raise ValueError('invalid evaluation loss')
                output.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                by_family[row['task_family']].append(record['full_answer_nll'])
                if (index + 1) % 150 == 0:
                    print('FORWARD_SELF_LIKELIHOOD_PROGRESS', op, index+1, '/', len(evaluation), flush=True)
        report = {'status': 'complete_exploratory', 'operation': op, 'selected_radius_l2': best['radius'],
                  'zero_update_selected': best['radius'] == 0, 'radius_search': grid,
                  'tuning_samples': len(tune_rows), 'evaluation_samples': len(evaluation),
                  'mean_evaluation_nll_by_family': {k: float(np.mean(v)) for k, v in by_family.items()},
                  'forward_direction_discovery_passes': source['forward_only_forward_passes'],
                  'tuning_forward_passes': len(tune_rows) * len(grid), 'evaluation_forward_passes': len(evaluation),
                  'backward_calls_in_this_method': 0, 'elapsed_seconds': round(time.monotonic()-started, 2),
                  'plan_sha256': discover.sha(run / 'plan.json'), 'direction_sha256': source['directions_sha256'],
                  'per_sample_sha256': discover.sha(dest / 'per_sample.jsonl'), 'script_sha256': discover.sha(Path(__file__)),
                  'limitations': ['Only eight random directions estimate the high-dimensional forward-only direction.',
                                  'Candidate references and span labels are not fully human reviewed.',
                                  'Tuning NLL is not task accuracy; zero step is permitted.']}
        discover.write_json(dest / 'summary.json', report)
        print('FORWARD_SELF_TUNE_COMPLETE', op, best['radius'], report['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                   'message': str(exc), 'traceback': traceback.format_exc()})
        raise


def generate(cfg, plan, run, op, offset, count):
    if offset < 0 or count < 1 or offset + count > cfg['evaluation_pairs_per_family']:
        raise ValueError('invalid evaluation slice')
    tune_folder = run / 'forward_only_self_tuned' / op / 'tune_and_likelihood'
    tuned = json.loads((tune_folder / 'summary.json').read_text(encoding='utf8'))
    if (tuned.get('status') != 'complete_exploratory' or tuned['plan_sha256'] != discover.sha(run / 'plan.json')
            or tuned['per_sample_sha256'] != discover.sha(tune_folder / 'per_sample.jsonl')):
        raise ValueError('invalid self-tuning result')
    allowed = {p for family in cfg['families'] for p in plan['pairs']['evaluation'][family][offset:offset+count]}
    rows = [r for r in discover.load_rows(cfg, plan, op, 'evaluation') if r['pair_id'] in allowed]
    if len(rows) != 5 * count:
        raise ValueError('evaluation slice mismatch')
    phase = f'offset_{offset:03d}_count_{count:03d}'
    dest = run / 'forward_only_self_tuned' / op / 'generation' / phase
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        model, named, coords, direction, source = setup(cfg, plan, run, op)
        if source['directions_sha256'] != tuned['direction_sha256']:
            raise ValueError('self-tuned direction changed')
        discover.apply(named, coords, float(tuned['selected_radius_l2']) * direction)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        ordered = sorted(rows, key=lambda r: (r['task_family'], len(r['tokenized']['input_ids']), r['sample_id']))
        metrics = defaultdict(Counter)
        prediction_path, score_path = dest / 'predictions.jsonl', dest / 'scores.jsonl'
        calls, generation_seconds = 0, 0.0
        with prediction_path.open('x', encoding='utf8', newline='\n') as pred, score_path.open('x', encoding='utf8', newline='\n') as score:
            for index in range(0, len(ordered), cfg['generation_batch_size']):
                batch = ordered[index:index+cfg['generation_batch_size']]
                jobs = []
                for row in batch:
                    messages = [{'role': 'user', 'content': row['prompt']}]
                    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    if list(ids) != row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]:
                        raise ValueError('stored prompt differs from tokenizer')
                    jobs.append(messages)
                answers, elapsed = core.generate(model, tokenizer, jobs, cfg['generation_max_new_tokens'])
                generation_seconds += elapsed
                for row, answer in zip(batch, answers, strict=True):
                    prediction = {'sample_id': row['sample_id'], 'response': answer['text'],
                                  'calls': [{k: v for k, v in answer.items() if k != 'text'}]}
                    scored = evaluator.evaluate(row, answer['text'])
                    pred.write(json.dumps(prediction, ensure_ascii=False, separators=(',', ':'))+'\n')
                    score.write(json.dumps(scored, ensure_ascii=False, separators=(',', ':'))+'\n')
                    for key, value in scored['metrics'].items():
                        bucket = metrics[(row['task_family'], key)]
                        bucket['total'] += 1
                        bucket['match' if value is True else 'not_match' if value is False else 'unavailable'] += 1
                    calls += 1
                pred.flush(); score.flush()
                if calls % 50 == 0 or calls == len(rows):
                    print('FORWARD_SELF_GENERATION_PROGRESS', op, phase, calls, '/', len(rows), flush=True)
        report = {'status': 'complete_exploratory_slice', 'operation': op, 'condition': 'forward_self_tuned',
                  'phase': phase, 'samples': len(rows), 'radius_l2': tuned['selected_radius_l2'],
                  'metrics_by_family': {family: {metric: dict(counts) for (fam, metric), counts in metrics.items() if fam == family}
                                        for family in cfg['families']},
                  'generation_seconds_batched': round(generation_seconds, 2), 'elapsed_seconds': round(time.monotonic()-started, 2),
                  'plan_sha256': discover.sha(run / 'plan.json'), 'tune_sha256': discover.sha(tune_folder / 'summary.json'),
                  'predictions_sha256': discover.sha(prediction_path), 'scores_sha256': discover.sha(score_path),
                  'limitations': ['Candidate references and labels remain partially unreviewed.',
                                  'Task families and output templates are known; zero radius is allowed.']}
        discover.write_json(dest / 'summary.json', report)
        print('FORWARD_SELF_GENERATION_COMPLETE', op, phase, calls, report['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                   'message': str(exc), 'traceback': traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--stage', choices=('discover', 'tune', 'generate'), required=True)
    parser.add_argument('--offset-per-family', type=int, default=0)
    parser.add_argument('--count-per-family', type=int, default=90)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('invalid operation')
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    if plan.get('status') != 'complete' or plan['config_sha256'] != discover.sha(CONFIG):
        raise ValueError('invalid plan')
    torch.set_grad_enabled(False)
    if args.stage == 'discover':
        forward_discover(cfg, plan, run, args.operation)
    elif args.stage == 'tune':
        tune(cfg, plan, run, args.operation)
    else:
        generate(cfg, plan, run, args.operation, args.offset_per_family, args.count_per_family)


if __name__ == '__main__':
    main()
