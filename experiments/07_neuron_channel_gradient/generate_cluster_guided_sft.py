#!/usr/bin/env python3
"""Generate paired development responses for one cluster-guided condition."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import importlib.util
import json
import os
import time
import traceback

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def generation_core():
    path = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'
    spec = importlib.util.spec_from_file_location('matched_generation_core', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', required=True)
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    condition = args.condition
    if condition not in cfg['conditions']:
        raise ValueError('unknown condition')
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    source = data / 'development_both_views.jsonl.gz'
    if manifest['status'] != cfg['data_manifest_status'] or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development provenance mismatch')
    rows = []
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_validation' or row['operation'] not in cfg['operations']:
                raise ValueError('unexpected development row')
            enc = row['tokenized']
            rows.append({key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation',
                         'task_family', 'instruction_language', 'prompt')}
                        | {'original_prompt_ids': enc['input_ids'][:enc['prompt_length']]})
    if len(rows) != 2600 or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('unexpected development task count')
    adapters = {}
    for op in cfg['operations']:
        folder = run / 'training' / condition / op
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        path = folder / 'adapter/adapter_model.safetensors'
        if (result.get('status') != 'complete' or result.get('condition') != condition or result.get('operation') != op
                or result.get('config_sha256') != sha(CONFIG) or result['adapter_sha256'] != sha(path)):
            raise ValueError('training artifact mismatch: ' + op)
        adapters[op] = {'folder': folder / 'adapter', 'sha256': result['adapter_sha256']}
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    if cfg['gpu_max_memory_fraction'] > .45:
        raise ValueError('GPU memory limit exceeds authorization')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    dest = run / 'generation' / condition
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    core = generation_core()
    started = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.eval()
        counts, generation_seconds = Counter(), 0.0
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for op in cfg['operations']:
                model = PeftModel.from_pretrained(model, adapters[op]['folder'], is_trainable=False)
                model.eval()
                selected = sorted((r for r in rows if r['operation'] == op),
                                  key=lambda r: (len(r['original_prompt_ids']), r['sample_id']))
                for offset in range(0, len(selected), cfg['generation_batch_size']):
                    batch = selected[offset:offset + cfg['generation_batch_size']]
                    jobs = []
                    for row in batch:
                        messages = [{'role': 'user', 'content': row['prompt']}]
                        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                            enable_thinking=False)
                        if list(ids) != row['original_prompt_ids']:
                            raise ValueError('stored prompt tokenization mismatch: ' + row['sample_id'])
                        jobs.append(messages)
                    generated, seconds = core.generate(model, tokenizer, jobs, cfg['generation_max_new_tokens'])
                    generation_seconds += seconds
                    for row, answer in zip(batch, generated, strict=True):
                        record = {'sample_id': row['sample_id'], 'response': answer['text'],
                                  'input_tokens': answer['input_tokens'], 'output_tokens': answer['output_tokens'],
                                  'hit_output_limit': answer['hit_output_limit'], 'batch_wall_seconds': answer['batch_wall_seconds']}
                        out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                        counts['samples'] += 1
                        counts['input_tokens'] += answer['input_tokens']
                        counts['output_tokens'] += answer['output_tokens']
                        counts['outputs_hit_limit'] += int(answer['hit_output_limit'])
                    out.flush()
                    if counts['samples'] % 100 == 0:
                        print('CLUSTER_GENERATION_PROGRESS', condition, op, counts['samples'], '/', len(rows), flush=True)
                model = model.unload()
                model.eval()
        if counts['samples'] != len(rows):
            raise ValueError('incomplete development generation')
        report = {'status': 'complete', 'condition': condition, 'split': 'candidate_validation',
                  'samples': len(rows), 'counts': dict(counts), 'data_sha256': sha(source),
                  'data_manifest_sha256': sha(data / 'manifest.json'), 'config_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)), 'generation_core_sha256': sha(Path(core.__file__)),
                  'prediction_sha256': sha(dest / 'predictions.jsonl'),
                  'adapter_sha256_by_operation': {op: info['sha256'] for op, info in adapters.items()},
                  'generation_max_new_tokens': cfg['generation_max_new_tokens'],
                  'batch_size': cfg['generation_batch_size'], 'decoding': 'greedy',
                  'generation_seconds_batched': generation_seconds,
                  'elapsed_including_load_seconds': time.monotonic() - started,
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3,
                  'limitations': cfg['limitations'] + ['Batched wall time is not single-request latency.']}
        (dest / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('CLUSTER_GENERATION_COMPLETE', condition, json.dumps(dict(counts)), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()},
            ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
