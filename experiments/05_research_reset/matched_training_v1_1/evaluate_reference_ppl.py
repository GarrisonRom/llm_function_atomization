#!/usr/bin/env python3
"""Score identical candidate-development references under matched conditions.

This is teacher-forced PPL, not a measure of correctness or human likeness.
It never reads the retained final test, changes weights, or executes code.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import generate_candidates as generation

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
PROTOCOL = ROOT / 'docs/protocols/matched_reference_ppl_v1_1.md'
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('base', 'prompt', 'sft', 'sft_prompt', 'span_focus', 'span_random')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_exp(mean):
    return math.exp(mean) if math.isfinite(mean) and mean < 700 else None


def score_status(prefix, target, context_limit):
    if not prefix or context_limit < 1:
        raise ValueError('nonempty prefix and positive context limit required')
    if not target:
        return 'empty_target'
    if len(prefix) + len(target) > context_limit:
        return 'context_overflow'
    return 'ok'


def answer_nll(logits, prefix_length, target):
    """Sum target-token losses, excluding prompt and EOS."""
    if prefix_length < 1 or not target:
        raise ValueError('nonempty prefix and target required')
    selected = logits[0, prefix_length - 1:prefix_length - 1 + len(target), :].float()
    if selected.shape[0] != len(target):
        raise ValueError('target/logit length mismatch')
    labels = torch.tensor(target, device=logits.device, dtype=torch.long)
    nll = float(F.cross_entropy(selected, labels, reduction='sum').item())
    if not math.isfinite(nll):
        raise ValueError('nonfinite target NLL')
    return nll


def summarize_record(groups, mode, row, result):
    strata = (('operation', row['operation']),
              ('family', row['operation'], row['task_family']),
              ('language', row['operation'], row['language']),
              ('source_language', row['operation'], row['task_family'], row['source_dataset'], row['language']),
              ('view', row['operation'], result['view']))
    for stratum in strata:
        group = groups[(mode, *stratum)]
        group['samples'] += 1
        if result['status'] == 'ok':
            group['scored'] += 1
            group['tokens'] += result['target_tokens']
            group['nll_sum'] += result['nll_sum']
        else:
            group[result['status']] += 1


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    data_dir = ROOT / cfg['data_directory']
    manifest_path = data_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    source = data_dir / 'development_both_views.jsonl.gz'
    if manifest.get('status') != 'complete_candidate_labels_unreviewed' or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('candidate development data provenance mismatch')
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 2600 or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('unexpected number or identity of development rows')
    if any(row['split'] != 'candidate_validation' or row['operation'] not in OPS or not isinstance(row['target'], str)
           for row in rows):
        raise ValueError('wrong split, operation or target')
    adapters = {}
    for mode in MODES:
        if mode.startswith(('sft', 'span_')):
            for op in OPS:
                folder = generation.adapter_folder(cfg, mode, op)
                result = folder / 'result.json'
                data = json.loads(result.read_text(encoding='utf8'))
                adapter = folder / 'adapter'
                if data['status'] != 'complete' or data['config_sha256'] != sha(CONFIG):
                    raise ValueError('incomplete or mismatched adapter: ' + str(folder))
                files = (adapter / 'adapter_config.json', adapter / 'adapter_model.safetensors')
                if any(not path.is_file() for path in files):
                    raise ValueError('missing adapter files: ' + str(folder))
                adapters[(mode, op)] = {'path': adapter, 'training_result_sha256': sha(result),
                                        'files_sha256': {path.name: sha(path) for path in files}}
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory for shared PPL evaluation')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    model_dir = ROOT / cfg['model']
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError('tokenizer EOS missing')
    prepared = {}
    for row in rows:
        enc = row['tokenized']
        prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
        target = tokenizer.encode(row['target'], add_special_tokens=False)
        prompt_length = enc['prompt_length']
        if (list(prefix) != enc['input_ids'][:prompt_length] or enc['input_ids'][prompt_length:] != target + [tokenizer.eos_token_id]
                or enc['target_roles'][-1:] != ['eos']):
            raise ValueError('frozen prompt or target tokenization mismatch: ' + row['sample_id'])
        guide = (generation.GUIDANCE_ZH if row['instruction_language'] == 'zh' else generation.GUIDANCE_EN)[row['operation']]
        guided = tokenizer.apply_chat_template([{'role': 'user', 'content': guide + '\n\n' + row['prompt']}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if not prefix or not guided:
            raise ValueError('empty prompt prefix: ' + row['sample_id'])
        prepared[row['sample_id']] = {'plain': list(prefix), 'guided': list(guided), 'target': target}

    base_dir = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
    dest = base_dir / 'reference_ppl_v1_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        limits = [int(n) for n in (getattr(tokenizer, 'model_max_length', None),
                                   getattr(model.config, 'max_position_embeddings', None))
                  if isinstance(n, int) and 0 < n < 10_000_000]
        if not limits:
            raise ValueError('unknown model context limit')
        context_limit = min(limits)
        model_files = sorted(path for path in model_dir.iterdir() if path.is_file() and
                             path.name.endswith(('.safetensors', '.json', '.model', '.txt')))
        if not any(path.name.endswith('.safetensors') for path in model_files):
            raise ValueError('base model weights missing')
        model_sha = {path.name: sha(path) for path in model_files}
        groups = defaultdict(lambda: {'samples': 0, 'scored': 0, 'tokens': 0, 'nll_sum': 0.0,
                                      'empty_target': 0, 'context_overflow': 0})
        count = 0
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for mode in MODES:
                guided = mode in ('prompt', 'sft_prompt')
                use_adapter = mode.startswith(('sft', 'span_'))
                for op in OPS:
                    if use_adapter:
                        model = PeftModel.from_pretrained(model, adapters[(mode, op)]['path'], is_trainable=False).eval()
                    selected = [row for row in rows if row['operation'] == op]
                    for row in selected:
                        tokenized = prepared[row['sample_id']]
                        prefix = tokenized['guided' if guided else 'plain']
                        target = tokenized['target']
                        status = score_status(prefix, target, context_limit)
                        record = {'mode': mode, 'sample_id': row['sample_id'], 'pair_id': row['pair_id'],
                                  'operation': op, 'task_family': row['task_family'], 'language': row['language'],
                                  'source_dataset': row['source_dataset'], 'group_keys': row['group_keys'],
                                  'view': 'counterbalanced' if 'original_sample_id' in row else 'original',
                                  'target_tokens': len(target), 'prompt_tokens': len(prefix), 'status': status,
                                  'nll_sum': None, 'mean_nll': None, 'ppl': None}
                        if status == 'ok':
                            inputs = torch.tensor([prefix + target], dtype=torch.long, device='cuda')
                            with torch.inference_mode():
                                logits = model(input_ids=inputs, use_cache=False).logits
                                nll = answer_nll(logits, len(prefix), target)
                            del inputs, logits
                            record['nll_sum'] = nll
                            record['mean_nll'] = nll / len(target)
                            record['ppl'] = safe_exp(record['mean_nll'])
                        out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                        summarize_record(groups, mode, row, record)
                        count += 1
                        if count % 200 == 0:
                            out.flush()
                            print('REFERENCE_PPL_PROGRESS', mode, op, count, '/', len(rows) * len(MODES), flush=True)
                    if use_adapter:
                        model = model.unload().eval()
                out.flush()
        if count != len(rows) * len(MODES):
            raise ValueError('incomplete reference PPL records')
        summary_groups = []
        for key, values in sorted(groups.items()):
            mean = values['nll_sum'] / values['tokens'] if values['tokens'] else None
            summary_groups.append({'keys': list(key), **values, 'token_mean_nll': mean,
                                   'corpus_ppl': safe_exp(mean) if mean is not None else None})
        output = dest / 'per_sample.jsonl'
        report = {'status': 'complete', 'split': 'candidate_validation', 'modes': list(MODES),
                  'records': count, 'groups': summary_groups, 'reference_sha256': sha(source),
                  'manifest_sha256': sha(manifest_path), 'config_sha256': sha(CONFIG),
                  'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(Path(__file__)),
                  'generation_script_sha256': sha(Path(generation.__file__)), 'per_sample_sha256': sha(output),
                  'model_files_sha256': model_sha,
                  'adapters': [{'mode': mode, 'operation': op, **{k: v for k, v in metadata.items() if k != 'path'}}
                               for (mode, op), metadata in sorted(adapters.items())],
                  'context_limit': context_limit, 'target_scope': 'reference text only, excluding EOS',
                  'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
                  'gpu': torch.cuda.get_device_name(0), 'dtype': 'bfloat16',
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'elapsed_seconds_including_load': time.monotonic() - started,
                  'limitations': ['Reference PPL measures predictability, not correctness or human likeness.',
                      'Skill retry is not represented by a teacher-forced reference PPL.',
                      'Span modes use ordinary SFT for Produce.',
                      'Candidate references, paired views and role labels are not fully human-reviewed.',
                      'Task and language strata vary in length, template and source.',
                      'Single-seed exploratory development data, not final test.']}
        (dest / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('REFERENCE_PPL_COMPLETE', json.dumps({'records': count, 'seconds': report['elapsed_seconds_including_load']}), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
