#!/usr/bin/env python3
"""Generate the same development cases with rewritten task directives."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
REWORDING = ROOT / 'configs/data/functional_skill_rewording_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def core_module():
    path = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'
    spec = importlib.util.spec_from_file_location('matched_generation_original', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def adapter_folders(cfg, run, data):
    provenance = json.loads((run / 'reused_adapter_provenance.json').read_text(encoding='utf8'))
    if (provenance.get('status') != 'verified_unchanged_training_data_and_config'
            or provenance.get('corrected_data_manifest_sha256') != sha(data / 'manifest.json')
            or provenance.get('new_config_sha256') != sha(CONFIG)):
        raise ValueError('reused adapter provenance mismatch')
    folders, metadata = {}, {}
    for op in cfg['operations']:
        if op == 'judge':
            folder = run / 'ordinary/judge'
        else:
            folder = ROOT / provenance['reused_adapters'][op]['folder']
        result = folder / 'result.json'
        weights = folder / 'adapter/adapter_model.safetensors'
        value = json.loads(result.read_text(encoding='utf8'))
        if (value.get('status') != 'complete' or value.get('operation') != op
                or value.get('data_sha256') != sha(data / f'train_{op}.jsonl.gz')
                or not weights.is_file()):
            raise ValueError('adapter or training provenance mismatch: ' + op)
        if op == 'judge':
            if value.get('config_sha256') != sha(CONFIG):
                raise ValueError('corrected Judge config mismatch')
        elif (sha(result) != provenance['reused_adapters'][op]['result_sha256']
              or sha(weights) != provenance['reused_adapters'][op]['weights_sha256']):
            raise ValueError('reused adapter changed after provenance capture: ' + op)
        folders[op] = folder / 'adapter'
        metadata[op] = {'result_sha256': sha(result), 'adapter_sha256': sha(weights),
                        'train_data_sha256': value['data_sha256']}
    return folders, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.mode not in cfg['conditions']:
        raise ValueError('unknown generation condition')
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    audit = json.loads((run / 'data_audit/summary.json').read_text(encoding='utf8'))
    source = data / 'development_both_views.jsonl.gz'
    if (manifest['status'] != 'complete_candidate_labels_unreviewed'
            or sha(source) != manifest['files'][source.name]['sha256']
            or audit.get('status') != 'candidate_reference_contract_audit_passed'
            or audit.get('data_manifest_sha256') != sha(data / 'manifest.json')):
        raise ValueError('development data or audit mismatch')
    core = core_module()
    rules = json.loads(REWORDING.read_text(encoding='utf8'))['rules']
    preflight = json.loads((run / 'reworded_preflight_v0_1/summary.json').read_text(encoding='utf8'))
    if (preflight.get('status') != 'passed' or preflight.get('references_sha256') != sha(source)
            or preflight.get('rewording_sha256') != sha(REWORDING)
            or preflight.get('generator_sha256') != sha(Path(__file__))
            or preflight.get('generator_core_sha256') != sha(Path(core.__file__))):
        raise ValueError('rewording preflight missing or stale')
    public = []
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_validation' or row['operation'] not in cfg['operations']:
                raise ValueError('unexpected development row')
            public.append({key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation',
                         'task_family', 'instruction_language')}
                         | {'prompt': core.reword_instruction(row, rules), 'original_prompt': row['prompt'],
                            'original_prompt_ids': row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]})
    if len(public) != 2600 or len({row['sample_id'] for row in public}) != 2600:
        raise ValueError('unexpected development row count')
    use_adapter = args.mode.startswith('sft')
    use_guidance = args.mode in ('prompt', 'skill', 'sft_prompt', 'sft_skill')
    use_skill = args.mode in ('skill', 'sft_skill')
    folders, model_meta = adapter_folders(cfg, run, data) if use_adapter else ({}, {})
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    if cfg['gpu_max_memory_fraction'] > 0.45:
        raise ValueError('GPU memory limit exceeds the agreed fraction')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    dest = run / 'generation_reworded_v0_1' / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.eval()
        counts = Counter()
        generation_seconds = 0.0
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for op in cfg['operations']:
                if use_adapter:
                    model = PeftModel.from_pretrained(model, folders[op], is_trainable=False)
                    model.eval()
                selected = sorted((row for row in public if row['operation'] == op),
                                  key=lambda row: (len(row['original_prompt_ids']), row['sample_id']))
                for offset in range(0, len(selected), cfg['generation_batch_size']):
                    batch = selected[offset:offset + cfg['generation_batch_size']]
                    jobs = []
                    for row in batch:
                        raw = [{'role': 'user', 'content': row['original_prompt']}]
                        ids = tokenizer.apply_chat_template(raw, tokenize=True, add_generation_prompt=True,
                                                            enable_thinking=False)
                        if list(ids) != row['original_prompt_ids']:
                            raise ValueError('stored prompt tokenization mismatch: ' + row['sample_id'])
                        guide = (core.GUIDANCE_ZH if row['instruction_language'] == 'zh' else core.GUIDANCE_EN)[op]
                        jobs.append([{'role': 'user', 'content': (guide + '\n\n' if use_guidance else '') + row['prompt']}])
                    first, elapsed = core.generate(model, tokenizer, jobs, cfg['generation_max_new_tokens'])
                    generation_seconds += elapsed
                    retry_jobs, retry_indices, statuses, feedback = [], [], [], []
                    for i, (row, answer) in enumerate(zip(batch, first, strict=True)):
                        # The row supplied here contains only public input and metadata.
                        state, message = core.public_check(row, answer['text']) if use_skill else ('not_run', '')
                        statuses.append(state)
                        feedback.append(message)
                        if state == 'fail':
                            retry_jobs.append(jobs[i] + [{'role': 'assistant', 'content': answer['text']},
                                {'role': 'user', 'content': 'Check feedback: ' + message + ' Return the required final output only.'}])
                            retry_indices.append(i)
                    retries = {}
                    if retry_jobs:
                        second, elapsed = core.generate(model, tokenizer, retry_jobs, cfg['generation_max_new_tokens'])
                        generation_seconds += elapsed
                        retries = dict(zip(retry_indices, second, strict=True))
                    for i, (row, initial) in enumerate(zip(batch, first, strict=True)):
                        final = retries.get(i, initial)
                        calls = [initial] + ([retries[i]] if i in retries else [])
                        counts['samples'] += 1
                        counts['calls'] += len(calls)
                        counts['retries'] += int(i in retries)
                        counts['input_tokens'] += sum(call['input_tokens'] for call in calls)
                        counts['output_tokens'] += sum(call['output_tokens'] for call in calls)
                        counts['outputs_hit_limit'] += int(final['hit_output_limit'])
                        counts['initial_check_' + statuses[i]] += 1
                        record = {'sample_id': row['sample_id'], 'response': final['text'],
                                  'first_response': initial['text'], 'public_check_status': statuses[i],
                                  'public_check_feedback': feedback[i], 'retry_used': i in retries,
                                  'calls': [{k: v for k, v in call.items() if k != 'text'} for call in calls]}
                        out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                    out.flush()
                    if counts['samples'] % 100 == 0:
                        print('GENERATION_PROGRESS', args.mode, op, counts['samples'], '/', len(public), flush=True)
                if use_adapter:
                    model = model.unload()
                    model.eval()
        if counts['samples'] != len(public):
            raise ValueError('incomplete prediction set')
        report = {'status': 'complete', 'mode': args.mode, 'view': 'reworded_v0_1',
                  'rewording_sha256': sha(REWORDING), 'preflight_sha256': sha(run / 'reworded_preflight_v0_1/summary.json'),
                  'split': 'candidate_validation',
                  'counts': dict(counts), 'data_sha256': sha(source), 'data_manifest_sha256': sha(data / 'manifest.json'),
                  'data_audit_sha256': sha(run / 'data_audit/summary.json'), 'config_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)), 'reused_generator_sha256': sha(Path(core.__file__)),
                  'prediction_sha256': sha(dest / 'predictions.jsonl'), 'adapter_provenance': model_meta,
                  'generation_max_new_tokens': cfg['generation_max_new_tokens'],
                  'batch_size': cfg['generation_batch_size'], 'decoding': 'greedy',
                  'generation_seconds_batched': generation_seconds, 'elapsed_including_load_seconds': time.monotonic() - started,
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3,
                  'limitations': cfg['limitations'] + ['Public checks cannot validate general semantic correctness.',
                       'Batched generation time is not an individual-request latency.',
                       'Reworded directives preserve the programmed output contract but have not been independently human reviewed.',
                       'Same materials and task families: this tests wording robustness, not new-domain generalization.']}
        (dest / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('GENERATION_COMPLETE', args.mode, json.dumps(dict(counts)), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
