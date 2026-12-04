#!/usr/bin/env python3
"""Incrementally score one operation/method/view on the 500 matched dev tasks."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import importlib.util
import json
import os
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
REWORD = ROOT / 'configs/data/functional_skill_rewording_v0_1.json'
CORE = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
OLD_RUN = ROOT / 'outputs/experiments/research_reset_v0_1/functional_skill_composition_v0_1'
OLD_CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    parser.add_argument('--condition', choices=('base', 'skill', 'ordinary', 'cluster_weighted',
                                                  'stratified_shuffle', 'cluster_weighted_skill'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.operation not in cfg['operations']:
        raise ValueError('invalid operation')
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    source = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if manifest['status'] != cfg['data_manifest_status'] or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development provenance mismatch')
    assignments_path = ROOT / cfg['cluster_directory'] / f"assignments_k{cfg['cluster_k']}.jsonl"
    wanted = set()
    with assignments_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] == 'candidate_validation' and row['operation'] == args.operation:
                wanted.add(row['sample_id'])
    if len(wanted) != 500:
        raise ValueError('unexpected matched development set')
    references = {}
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in wanted:
                if row['sample_id'] in references:
                    raise ValueError('duplicate reference')
                references[row['sample_id']] = row
    if set(references) != wanted:
        raise ValueError('reference and sample ID mismatch')
    counts_by_family = Counter(row['task_family'] for row in references.values())
    if len(counts_by_family) != 5 or set(counts_by_family.values()) != {100}:
        raise ValueError('unexpected family balance')
    core = module('incremental_generation_core', CORE)
    evaluator = module('incremental_evaluator', EVALUATOR)
    rules = json.loads(REWORD.read_text(encoding='utf8'))['rules']
    dest = run / 'incremental_evaluation' / args.operation / args.view / args.condition
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        historic = args.condition in ('base', 'skill')
        if historic:
            folder = OLD_RUN / ('generation' if args.view == 'original' else 'generation_reworded_v0_1') / args.condition
            result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
            old_cfg = json.loads(OLD_CONFIG.read_text(encoding='utf8'))
            if (result.get('status') != 'complete' or result['data_sha256'] != sha(source)
                    or result['prediction_sha256'] != sha(folder / 'predictions.jsonl')
                    or result['generation_max_new_tokens'] != cfg['generation_max_new_tokens']
                    or result['batch_size'] != cfg['generation_batch_size']
                    or result['decoding'] != 'greedy' or old_cfg['model'] != cfg['model']):
                raise ValueError('historical comparison provenance mismatch')
            if args.view == 'reworded' and result.get('rewording_sha256') != sha(REWORD):
                raise ValueError('historical rewording differs')
            predictions = {}
            with (folder / 'predictions.jsonl').open(encoding='utf8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['sample_id'] in wanted:
                        if row['sample_id'] in predictions:
                            raise ValueError('duplicate historical prediction')
                        predictions[row['sample_id']] = row
            if set(predictions) != wanted:
                raise ValueError('historical prediction IDs differ')
            provenance = {'type': 'historical_reused', 'original_result_sha256': sha(folder / 'result.json'),
                          'original_predictions_sha256': sha(folder / 'predictions.jsonl'),
                          'historical_generation_seconds_batched': result.get('generation_seconds_batched')}
        else:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            selected_condition = 'cluster_weighted' if args.condition == 'cluster_weighted_skill' else args.condition
            folder = run / 'training' / selected_condition / args.operation
            result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
            adapter = folder / 'adapter'
            if (result.get('status') != 'complete' or result['condition'] != selected_condition
                    or result['operation'] != args.operation or result['config_sha256'] != sha(CONFIG)
                    or result['adapter_sha256'] != sha(adapter / 'adapter_model.safetensors')):
                raise ValueError('training adapter provenance mismatch')
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            free, _ = torch.cuda.mem_get_info()
            if free < 15.0 * 1024**3:
                raise RuntimeError('insufficient free memory for sharing GPU')
            torch.cuda.set_per_process_memory_fraction(.30)
            torch.set_num_threads(2)
            tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
            use_skill = args.condition == 'cluster_weighted_skill'
            ordered = sorted(references.values(), key=lambda r: (r['task_family'], len(r['tokenized']['input_ids']), r['sample_id']))
            predictions = {}
            generation_seconds = 0.0
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(ordered), cfg['generation_batch_size']):
                batch = ordered[offset:offset + cfg['generation_batch_size']]
                jobs, public = [], []
                for row in batch:
                    original = [{'role': 'user', 'content': row['prompt']}]
                    ids = tokenizer.apply_chat_template(original, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    enc = row['tokenized']
                    if list(ids) != enc['input_ids'][:enc['prompt_length']]:
                        raise ValueError('original tokenization mismatch')
                    prompt = row['prompt'] if args.view == 'original' else core.reword_instruction(row, rules)
                    guide = (core.GUIDANCE_ZH if row['instruction_language'] == 'zh' else core.GUIDANCE_EN)[args.operation]
                    public.append({'operation': row['operation'], 'task_family': row['task_family'], 'prompt': prompt})
                    jobs.append([{'role': 'user', 'content': (guide + '\n\n' if use_skill else '') + prompt}])
                answers, elapsed = core.generate(model, tokenizer, jobs, cfg['generation_max_new_tokens'])
                generation_seconds += elapsed
                retries, index = [], []
                checks = []
                for i, answer in enumerate(answers):
                    state, feedback = core.public_check(public[i], answer['text']) if use_skill else ('not_run', '')
                    checks.append((state, feedback))
                    if state == 'fail':
                        retries.append(jobs[i] + [{'role': 'assistant', 'content': answer['text']},
                              {'role': 'user', 'content': 'Check feedback: ' + feedback + ' Return the required final output only.'}])
                        index.append(i)
                replacement = {}
                if retries:
                    other, elapsed = core.generate(model, tokenizer, retries, cfg['generation_max_new_tokens'])
                    generation_seconds += elapsed
                    replacement = dict(zip(index, other, strict=True))
                for i, (row, answer) in enumerate(zip(batch, answers, strict=True)):
                    final = replacement.get(i, answer)
                    calls = [answer] + ([replacement[i]] if i in replacement else [])
                    predictions[row['sample_id']] = {'sample_id': row['sample_id'], 'response': final['text'],
                        'first_response': answer['text'], 'public_check_status': checks[i][0],
                        'retry_used': i in replacement, 'calls': [{k: v for k, v in call.items() if k != 'text'} for call in calls]}
                if len(predictions) % 50 == 0:
                    print('INCREMENTAL_GENERATION_PROGRESS', args.operation, args.view, args.condition,
                          len(predictions), '/', len(ordered), flush=True)
            provenance = {'type': 'new_generation', 'adapter_sha256': sha(adapter / 'adapter_model.safetensors'),
                          'training_result_sha256': sha(folder / 'result.json'),
                          'generation_seconds_batched': generation_seconds,
                          'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                          'gpu_memory_fraction_limit': .30}
        by_family = defaultdict(lambda: defaultdict(Counter))
        costs = Counter()
        with (dest / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as pred, \
             (dest / 'scores.jsonl').open('x', encoding='utf8', newline='\n') as score:
            for sample in sorted(wanted):
                prediction, row = predictions[sample], references[sample]
                scored = evaluator.evaluate(row, prediction['response'])
                pred.write(json.dumps(prediction, ensure_ascii=False, separators=(',', ':')) + '\n')
                score.write(json.dumps(scored, ensure_ascii=False, separators=(',', ':')) + '\n')
                for metric, value in scored['metrics'].items():
                    bucket = by_family[row['task_family']][metric]
                    bucket['total'] += 1
                    bucket['match' if value is True else 'not_match' if value is False else 'unavailable'] += 1
                costs['samples'] += 1
                costs['retries'] += int(prediction.get('retry_used', False))
                for call in prediction.get('calls', []):
                    costs['calls'] += 1
                    costs['input_tokens'] += int(call.get('input_tokens', 0))
                    costs['output_tokens'] += int(call.get('output_tokens', 0))
                    costs['outputs_hit_limit'] += int(call.get('hit_output_limit', False))
        report = {'status': 'complete_exploratory', 'operation': args.operation, 'condition': args.condition,
                  'view': args.view, 'samples': len(wanted), 'family_counts': dict(counts_by_family),
                  'metrics_by_family': {family: {metric: dict(c) for metric, c in metrics.items()}
                                        for family, metrics in by_family.items()},
                  'costs': dict(costs), 'provenance': provenance, 'source_sha256': sha(source),
                  'assignment_sha256': sha(assignments_path), 'config_sha256': sha(CONFIG),
                  'rewording_sha256': sha(REWORD) if args.view == 'reworded' else None,
                  'evaluator_sha256': sha(EVALUATOR), 'generation_core_sha256': sha(CORE),
                  'script_sha256': sha(Path(__file__)), 'predictions_sha256': sha(dest / 'predictions.jsonl'),
                  'scores_sha256': sha(dest / 'scores.jsonl'), 'elapsed_seconds': round(time.monotonic() - started, 2),
                  'limitations': cfg['limitations'] + ['500 views cover five familiar families and known templates.',
                       'Historical Base/Skill outputs were generated earlier on the same examples and model config.',
                       'Skill is a fixed prompt plus public checks and up to one retry; extra calls cost more.',
                       'Rewording preserves programmed contracts but has not had independent semantic review.',
                       'Natural-language reasons are not semantically scored; finite code tests are incomplete.']}
        (dest / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('INCREMENTAL_EVALUATION_COMPLETE', args.operation, args.view, args.condition,
              json.dumps({'samples': len(wanted), 'costs': dict(costs), 'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()},
            ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
