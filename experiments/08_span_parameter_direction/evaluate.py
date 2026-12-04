#!/usr/bin/env python3
"""Evaluate parameter directions, SFT and Skill on source-disjoint dev tasks."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import importlib.util
import json
import math
import os
import time
import traceback

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'
CORE = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


discover = module('span_discovery', Path(__file__).with_name('discover.py'))
core = module('span_generation_core', CORE)
evaluator = module('span_candidate_evaluator', EVALUATOR)


def history_predictions(cfg, plan, condition, op, wanted):
    if condition in ('base', 'skill'):
        folder = ROOT / 'outputs/experiments/research_reset_v0_1/functional_skill_composition_v0_1/generation' / condition
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        predpath = folder / 'predictions.jsonl'
        if (result.get('status') != 'complete' or result.get('data_sha256') != plan['source_sha256']['development_both_views.jsonl.gz']
                or result.get('generation_max_new_tokens') != cfg['generation_max_new_tokens']
                or result.get('batch_size') != cfg['generation_batch_size'] or result.get('decoding') != 'greedy'
                or result.get('prediction_sha256') != discover.sha(predpath)):
            raise ValueError('historical base or skill provenance mismatch')
        provenance = {'type': 'historical', 'source': str(folder.relative_to(ROOT)), 'result_sha256': discover.sha(folder / 'result.json')}
    elif condition == 'full_sft' and op in ('produce', 'judge'):
        folder = ROOT / 'outputs/experiments/research_reset_v0_1/cluster_guided_sft_v0_1/incremental_evaluation' / op / 'original/ordinary'
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
        predpath = folder / 'predictions.jsonl'
        adapter = ROOT / f'outputs/experiments/research_reset_v0_1/cluster_guided_sft_v0_1/training/ordinary/{op}/adapter/adapter_model.safetensors'
        if (summary.get('status') != 'complete_exploratory' or summary.get('source_sha256') != plan['source_sha256']['development_both_views.jsonl.gz']
                or summary.get('predictions_sha256') != discover.sha(predpath)
                or summary.get('provenance', {}).get('adapter_sha256') != discover.sha(adapter)):
            raise ValueError('historical full SFT provenance mismatch')
        provenance = {'type': 'historical', 'source': str(folder.relative_to(ROOT)), 'result_sha256': discover.sha(folder / 'summary.json')}
    else:
        return None, None
    result = {}
    with predpath.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in wanted:
                if row['sample_id'] in result:
                    raise ValueError('duplicate historical prediction')
                result[row['sample_id']] = row
    if set(result) != wanted:
        raise ValueError('historical predictions missing selected samples')
    return result, provenance


def load_model(cfg, plan, run, op, condition):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError(f'insufficient free GPU memory: {free/1024**3:.2f} GiB')
    if cfg['gpu_max_memory_fraction'] > .4:
        raise ValueError('GPU memory fraction exceeds configured limit')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    adapter = ROOT / cfg['initial_adapter']
    if condition == 'fewshot_sft':
        folder = run / 'fewshot_sft' / op
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        adapter = folder / 'adapter'
        if result.get('status') != 'complete' or result.get('adapter_sha256') != discover.sha(adapter / 'adapter_model.safetensors'):
            raise ValueError('few-shot SFT result mismatch')
    elif condition == 'full_sft':
        folder = ROOT / f'outputs/experiments/research_reset_v0_1/cluster_guided_sft_v0_1/training/ordinary/{op}'
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        adapter = folder / 'adapter'
        if result.get('status') != 'complete' or result.get('adapter_sha256') != discover.sha(adapter / 'adapter_model.safetensors'):
            raise ValueError('full SFT result mismatch')
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
              torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    provenance = {'type': 'new_generation', 'adapter_sha256': discover.sha(adapter / 'adapter_model.safetensors')}
    if condition not in ('fewshot_sft', 'full_sft'):
        source_op = cfg['operations'][(cfg['operations'].index(op) + 1) % len(cfg['operations'])] if condition == 'other_function' else op
        folder = run / 'discovery' / source_op
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        own = json.loads((run / 'discovery' / op / 'result.json').read_text(encoding='utf8'))
        direction_file, coords_file = folder / 'directions.npz', folder / 'coordinates.json'
        if (result.get('status') != 'complete' or own.get('status') != 'complete'
                or result['plan_sha256'] != discover.sha(run / 'plan.json')
                or result['directions_sha256'] != discover.sha(direction_file)
                or result['coordinates_sha256'] != discover.sha(coords_file)):
            raise ValueError('direction provenance mismatch')
        source_coords = json.loads(coords_file.read_text(encoding='utf8'))
        own_coords = json.loads((run / 'discovery' / op / 'coordinates.json').read_text(encoding='utf8'))
        if source_coords != own_coords:
            raise ValueError('direction coordinates differ across operations')
        key = {'whole': 'whole', 'primary': cfg['primary_role'][op], 'random': 'random',
               'forward_only': 'forward_only', 'other_function': cfg['primary_role'][source_op],
               'primary_skill': cfg['primary_role'][op], 'evidence': 'evidence',
               'reason': 'reason', 'preserved_content': 'preserved_content'}[condition]
        with np.load(direction_file) as source:
            if key not in source:
                raise ValueError('direction unavailable for role ' + key)
            vector = torch.from_numpy(source[key].copy()).cuda()
        norm = float(torch.linalg.vector_norm(vector))
        if not math.isclose(norm, 1., rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError('direction is not unit norm')
        named = [(name, p) for name, p in model.named_parameters() if '.lora_B.' in name]
        if [n for n, _ in named] != [c['name'] for c in source_coords]:
            raise ValueError('model parameter coordinates do not match')
        if any(torch.count_nonzero(p).item() for _, p in named):
            raise ValueError('direction initial B is not zero')
        radius = float(own['selected_radius_l2'])
        discover.apply(named, source_coords, radius * vector)
        actual = math.sqrt(sum(float(p.detach().float().square().sum()) for _, p in named))
        if not math.isclose(actual, radius, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError('direction application norm differs')
        provenance.update({'direction_operation': source_op, 'direction_role': key, 'radius_l2': radius,
                           'actual_delta_l2': actual, 'direction_sha256': discover.sha(direction_file),
                           'discovery_result_sha256': discover.sha(folder / 'result.json')})
    return tokenizer, model, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--condition', required=True, choices=('base', 'skill', 'full_sft', 'fewshot_sft', 'whole', 'primary',
                              'random', 'other_function', 'forward_only', 'primary_skill', 'evidence', 'reason', 'preserved_content'))
    parser.add_argument('--offset-per-family', type=int, default=0)
    parser.add_argument('--count-per-family', type=int, required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op, condition = args.operation, args.condition
    if op not in cfg['operations'] or args.offset_per_family < 0 or args.count_per_family < 1:
        raise ValueError('invalid evaluation selection')
    if args.offset_per_family + args.count_per_family > cfg['evaluation_pairs_per_family']:
        raise ValueError('evaluation slice exceeds held-out pool')
    if condition in ('evidence', 'reason', 'preserved_content') and condition not in cfg['extra_roles'][op]:
        raise ValueError('role unavailable for operation')
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    if plan.get('status') != 'complete' or plan['config_sha256'] != discover.sha(CONFIG):
        raise ValueError('invalid plan')
    all_rows = discover.load_rows(cfg, plan, op, 'evaluation')
    allowed = {p for family in cfg['families'] for p in
               plan['pairs']['evaluation'][family][args.offset_per_family:args.offset_per_family + args.count_per_family]}
    rows = [r for r in all_rows if r['pair_id'] in allowed]
    if len(rows) != 5 * args.count_per_family or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('selected evaluation rows missing or duplicated')
    phase = f"offset_{args.offset_per_family:03d}_count_{args.count_per_family:03d}"
    dest = run / 'evaluation' / op / phase / condition
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        predictions, provenance = history_predictions(cfg, plan, condition, op, {r['sample_id'] for r in rows})
        generation_seconds = 0.0
        peak = None
        if predictions is None:
            tokenizer, model, provenance = load_model(cfg, plan, run, op, condition)
            torch.cuda.reset_peak_memory_stats()
            predictions = {}
            use_skill = condition == 'primary_skill'
            ordered = sorted(rows, key=lambda r: (r['task_family'], len(r['tokenized']['input_ids']), r['sample_id']))
            with (dest / 'partial_predictions.jsonl').open('x', encoding='utf8', newline='\n') as partial:
                for offset in range(0, len(ordered), cfg['generation_batch_size']):
                    batch = ordered[offset:offset+cfg['generation_batch_size']]
                    jobs, public = [], []
                    for row in batch:
                        orig = [{'role': 'user', 'content': row['prompt']}]
                        ids = tokenizer.apply_chat_template(orig, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                        if list(ids) != row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]:
                            raise ValueError('prompt tokenization mismatch')
                        guide = (core.GUIDANCE_ZH if row['instruction_language'] == 'zh' else core.GUIDANCE_EN)[op]
                        jobs.append([{'role': 'user', 'content': (guide + '\n\n' if use_skill else '') + row['prompt']}])
                        public.append({'operation': op, 'task_family': row['task_family'], 'prompt': row['prompt']})
                    answers, elapsed = core.generate(model, tokenizer, jobs, cfg['generation_max_new_tokens'])
                    generation_seconds += elapsed
                    checks = [core.public_check(public[i], x['text']) if use_skill else ('not_run', '') for i, x in enumerate(answers)]
                    indices = [i for i, (status, _) in enumerate(checks) if status == 'fail']
                    retry_jobs = [jobs[i] + [{'role': 'assistant', 'content': answers[i]['text']},
                                  {'role': 'user', 'content': 'Check feedback: ' + checks[i][1] + ' Return the required final output only.'}] for i in indices]
                    retries = {}
                    if retry_jobs:
                        retried, elapsed = core.generate(model, tokenizer, retry_jobs, cfg['generation_max_new_tokens'])
                        generation_seconds += elapsed
                        retries = dict(zip(indices, retried, strict=True))
                    for index, (row, answer) in enumerate(zip(batch, answers, strict=True)):
                        final = retries.get(index, answer)
                        calls = [answer] + ([retries[index]] if index in retries else [])
                        value = {'sample_id': row['sample_id'], 'response': final['text'], 'first_response': answer['text'],
                                 'public_check_status': checks[index][0], 'retry_used': index in retries,
                                 'calls': [{k: v for k, v in call.items() if k != 'text'} for call in calls]}
                        predictions[row['sample_id']] = value
                        partial.write(json.dumps(value, ensure_ascii=False) + '\n')
                    partial.flush()
                    if len(predictions) % 25 == 0 or len(predictions) == len(rows):
                        print('EVALUATION_PROGRESS', op, condition, phase, len(predictions), '/', len(rows), flush=True)
            peak = round(torch.cuda.max_memory_allocated()/1024**3, 3)
        metrics, costs = defaultdict(Counter), Counter()
        with (dest / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as pred, \
             (dest / 'scores.jsonl').open('x', encoding='utf8', newline='\n') as score:
            for row in rows:
                prediction = predictions[row['sample_id']]
                scored = evaluator.evaluate(row, prediction['response'])
                pred.write(json.dumps(prediction, ensure_ascii=False, separators=(',', ':')) + '\n')
                score.write(json.dumps(scored, ensure_ascii=False, separators=(',', ':')) + '\n')
                for key, value in scored['metrics'].items():
                    bucket = metrics[(row['task_family'], key)]
                    bucket['total'] += 1
                    bucket['match' if value is True else 'not_match' if value is False else 'unavailable'] += 1
                costs['samples'] += 1
                costs['retries'] += int(prediction.get('retry_used', False))
                for call in prediction.get('calls', []):
                    costs['calls'] += 1
                    costs['input_tokens'] += int(call.get('input_tokens', 0))
                    costs['output_tokens'] += int(call.get('output_tokens', 0))
                    costs['outputs_hit_limit'] += int(call.get('hit_output_limit', False))
        summary = {'status': 'complete_exploratory_slice', 'operation': op, 'condition': condition, 'phase': phase,
                   'samples': len(rows), 'counts_by_family': dict(Counter(r['task_family'] for r in rows)),
                   'metrics_by_family': {family: {metric: dict(count) for (fam, metric), count in metrics.items() if fam == family}
                                         for family in cfg['families']},
                   'costs': dict(costs), 'generation_seconds_batched': round(generation_seconds, 2),
                   'elapsed_seconds': round(time.monotonic()-started, 2), 'peak_allocated_gib': peak,
                   'provenance': provenance, 'plan_sha256': discover.sha(run / 'plan.json'),
                   'predictions_sha256': discover.sha(dest / 'predictions.jsonl'),
                   'scores_sha256': discover.sha(dest / 'scores.jsonl'), 'evaluator_sha256': discover.sha(EVALUATOR),
                   'limitations': ['Development only, source references and span labels not all independently reviewed.',
                                   'Same familiar families and templates; natural-language reasons not semantically evaluated.',
                                   'All unavailable values are reported separately from mismatches.',
                                   'Teacher-forced NLL tuned radius, independent from this evaluation slice.']}
        discover.write_json(dest / 'summary.json', summary)
        print('EVALUATION_COMPLETE', op, condition, phase, len(rows), summary['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discover.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                  'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
