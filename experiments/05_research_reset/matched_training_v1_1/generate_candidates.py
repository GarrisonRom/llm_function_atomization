#!/usr/bin/env python3
"""Generate development answers with base, prompt, skill, or SFT conditions.

Skill adds the same task guidance as Prompt, plus a public format check and at
most one retry. Python tasks may also use tests parsed from the prompt through
the restricted interpreter. Reference answers and hidden tests never enter a
model prompt or the Skill check. Existing prediction directories are preserved.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import safe_code_verifier_v0_10 as safe_code

CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
REWORDING = ROOT / 'configs/data/matched_development_rewording_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('base', 'prompt', 'skill', 'sft', 'sft_prompt', 'sft_skill', 'span_focus', 'span_random')
JSON_FIELDS = {
    ('reading_qa_exact_control', 'judge'): ('verdict', 'evidence'),
    ('reading_qa_exact_control', 'choose'): ('choice', 'answer'),
    ('source_multiple_choice', 'judge'): ('verdict', 'answer_id'),
    ('source_multiple_choice', 'choose'): ('choice', 'answer'),
    ('source_multiple_choice', 'change'): ('choice', 'answer'),
    ('synthetic_constraint_table', 'choose'): ('decision', 'reason', 'assessments'),
    ('synthetic_python_repair', 'judge'): ('verdict', 'evidence'),
    ('synthetic_python_repair', 'choose'): ('choice',),
    ('chinese_counterfactual_edit', 'judge'): ('verdict', 'reference'),
    ('chinese_counterfactual_edit', 'choose'): ('choice', 'replacement'),
}
GUIDANCE_EN = {
    'produce': 'Follow the task instructions and use the provided material. Return only the requested output.',
    'judge': 'Check each claim against the supplied material. Distinguish the conclusion from its evidence. Follow the requested output format.',
    'choose': 'Compare the candidates with all stated constraints before choosing; follow any abstention rule. Use the requested output format.',
    'change': 'Apply the requested change, preserve all unaffected content and satisfy the supplied constraints. Return only the requested output.',
}
GUIDANCE_ZH = {
    'produce': '遵循任务要求，使用给定材料，只返回指定的输出。',
    'judge': '逐项依据给定材料核对，区分结论和依据，并遵循要求的输出格式。',
    'choose': '先用所有给定约束比较候选项，遵循弃答规则和指定输出格式。',
    'change': '完成指定修改，保留不受影响的内容并满足约束，只返回指定输出。',
}
TABLE_LINE = re.compile(r'^([^|\r\n]+?)\s*\|\s*conclusion:\s*(.*?)\s*\|\s*evidence:\s*(.*?)\s*\|\s*reason:\s*(.*?)\s*$')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate key')
        result[key] = value
    return result


def reword_instruction(row, rules):
    """Replace just the task directive; preserve its original output contract."""
    spans = [span for span in row['input_spans'] if span['role'] == 'task_instruction']
    if len(spans) != 1:
        raise ValueError('expected exactly one task instruction')
    span = spans[0]
    prompt = row['prompt']
    start, end = span['start'], span['end']
    if span['field'] != 'prompt' or not (0 <= start < end <= len(prompt)):
        raise ValueError('invalid task instruction span')
    directive, contract = rules[row['task_family']][row['instruction_language']][row['operation']]
    original = prompt[start:end]
    stripped = original.rstrip()
    if not stripped.endswith(' ' + contract):
        raise ValueError('original output contract mismatch: ' + row['sample_id'])
    old_directive = stripped[:-len(contract)].rstrip()
    if not old_directive or not directive or not contract:
        raise ValueError('empty instruction component')
    if (row['task_family'], row['operation']) == ('synthetic_constraint_table', 'judge') and 'null means unknown' in old_directive.lower():
        directive += ' A null table value means unknown.'
    replacement = directive + ' ' + contract + original[len(stripped):]
    if ' '.join(replacement.split()) == ' '.join(original.split()):
        raise ValueError('instruction did not change')
    return prompt[:start] + replacement + prompt[end:]


def public_check(row, response):
    """Return (status, feedback); status is pass, fail, or unavailable."""
    if not response.strip():
        return 'fail', 'The answer is empty. Return the required output.'
    key = (row['task_family'], row['operation'])
    if key in JSON_FIELDS:
        try:
            obj = json.loads(response, object_pairs_hook=unique_object,
                             parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
            valid = isinstance(obj, dict) and all(isinstance(obj.get(field), str) for field in JSON_FIELDS[key])
        except (TypeError, ValueError, RecursionError):
            valid = False
        return ('pass', 'JSON field format passes.') if valid else (
            'fail', 'Return a JSON object with these string fields: ' + ', '.join(JSON_FIELDS[key]) + '.')
    if key == ('synthetic_constraint_table', 'judge'):
        claims_text = row['prompt'].split('Claims:', 1)
        if len(claims_text) != 2:
            return 'unavailable', 'Could not locate the public claims section.'
        ids = re.findall(r'(?m)^\s*(s\d+)\s*:', claims_text[1])
        parsed = [TABLE_LINE.fullmatch(line) for line in response.splitlines()]
        found = [match.group(1).strip() for match in parsed if match]
        valid = bool(ids) and all(parsed) and len(found) == len(set(found)) and set(found) == set(ids)
        return ('pass', 'Claim line format passes.') if valid else (
            'fail', 'Use one requested conclusion/evidence/reason line for every claim ID in the input.')
    if row['task_family'] == 'synthetic_python_repair' and row['operation'] in ('produce', 'change'):
        try:
            tree = ast.parse(response)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != 'solve':
                return 'fail', 'Return only a complete Python function named solve.'
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return 'fail', 'Return only a syntactically valid Python function named solve.'
        match = re.search(r'(?m)^Public tests:\s*(\[.*\])\s*$', row['prompt'])
        if not match:
            return 'unavailable', 'No public tests could be parsed from the task input.'
        try:
            tests = json.loads(match.group(1))
            result = safe_code.verify(response, tests)
        except (ValueError, KeyError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
            return 'unavailable', 'Public tests or Python syntax exceed the restricted checker.'
        if result['all_passed']:
            return 'pass', 'The public tests in the input pass.'
        return 'fail', 'The function failed at least one public test shown in the task. Revise it.'
    return 'unavailable', 'No independent public format check for this task.'


def response_tokens(ids, eos, pad):
    values = ids.tolist()
    for i, value in enumerate(values):
        if value == eos:
            return i + 1, False
        if value == pad and pad != eos:
            return i, False
    return len(values), True


def adapter_folder(cfg, mode, op):
    if mode.startswith('span_') and op != 'produce':
        condition = mode.removeprefix('span_')
        return ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/span_interventions_v1_1' / condition / op
    return ROOT / cfg['output_directory'] / op


def generate(model, tokenizer, jobs, limit):
    texts = [tokenizer.apply_chat_template(job, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for job in jobs]
    inputs = tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=limit,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                                use_cache=True)
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    tail = output[:, inputs['input_ids'].shape[1]:]
    decoded = tokenizer.batch_decode(tail, skip_special_tokens=True)
    result = []
    for i, text in enumerate(decoded):
        tokens, hit = response_tokens(tail[i], tokenizer.eos_token_id, tokenizer.pad_token_id)
        result.append({'text': text, 'input_tokens': int(inputs['attention_mask'][i].sum()),
                       'output_tokens': tokens, 'hit_output_limit': hit and tokens == limit,
                       'batch_size': len(jobs), 'batch_wall_seconds': seconds})
    return result, seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=MODES, required=True)
    ap.add_argument('--view', choices=('original', 'reworded'), default='original')
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory for shared evaluation')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    data = ROOT / cfg['data_directory']
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    source = data / 'development_both_views.jsonl.gz'
    if manifest['status'] != 'complete_candidate_labels_unreviewed' or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development data provenance mismatch')
    rewrite_rules = json.loads(REWORDING.read_text(encoding='utf8'))['rules'] if args.view == 'reworded' else None
    public = []
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_validation' or row['operation'] not in OPS:
                raise ValueError('unexpected development row')
            enc = row['tokenized']
            public.append({k: row[k] for k in ('sample_id', 'pair_id', 'split', 'operation', 'task_family',
                                                'instruction_language')}
                          | {'prompt': reword_instruction(row, rewrite_rules) if rewrite_rules else row['prompt'],
                             'original_prompt': row['prompt'],
                             'original_prompt_ids': enc['input_ids'][:enc['prompt_length']]})
    if len(public) != 2600 or len({row['sample_id'] for row in public}) != len(public):
        raise ValueError('unexpected development sample count')
    generation_dir = 'generation' if args.view == 'original' else 'generation_reworded_v1_1'
    dest = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1' / generation_dir / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    if args.mode.startswith(('sft', 'span_')):
        for op in OPS:
            result = adapter_folder(cfg, args.mode, op) / 'result.json'
            if not result.exists() or json.loads(result.read_text(encoding='utf8')).get('status') != 'complete':
                raise ValueError('missing completed SFT adapter: ' + op)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.eval()
        use_guidance = args.mode in ('prompt', 'skill', 'sft_prompt', 'sft_skill')
        use_skill = args.mode in ('skill', 'sft_skill')
        use_adapter = args.mode.startswith(('sft', 'span_'))
        batch_size, limit = 2, 512
        counts, total_generation_seconds = Counter(), 0.0
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for op in OPS:
                if use_adapter:
                    adapter = adapter_folder(cfg, args.mode, op) / 'adapter'
                    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
                    model.eval()
                selected = sorted((row for row in public if row['operation'] == op),
                                  key=lambda row: (len(row['original_prompt_ids']), row['sample_id']))
                for offset in range(0, len(selected), batch_size):
                    batch = selected[offset:offset + batch_size]
                    jobs = []
                    for row in batch:
                        if not use_guidance:
                            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': row['original_prompt']}],
                                  tokenize=True, add_generation_prompt=True, enable_thinking=False)
                            if list(ids) != row['original_prompt_ids']:
                                raise ValueError('stored prompt tokenization mismatch')
                        guide = (GUIDANCE_ZH if row['instruction_language'] == 'zh' else GUIDANCE_EN)[op]
                        text = (guide + '\n\n' if use_guidance else '') + row['prompt']
                        jobs.append([{'role': 'user', 'content': text}])
                    first, seconds = generate(model, tokenizer, jobs, limit)
                    total_generation_seconds += seconds
                    retry_jobs, retry_index, statuses, feedbacks = [], [], [], []
                    for i, (row, generated) in enumerate(zip(batch, first, strict=True)):
                        status, feedback = public_check(row, generated['text']) if use_skill else ('not_run', '')
                        statuses.append(status); feedbacks.append(feedback)
                        if status == 'fail':
                            retry_jobs.append(jobs[i] + [{'role': 'assistant', 'content': generated['text']},
                                {'role': 'user', 'content': 'Check feedback: ' + feedback + ' Return the required final output only.'}])
                            retry_index.append(i)
                    retry = {}
                    if retry_jobs:
                        second, seconds = generate(model, tokenizer, retry_jobs, limit)
                        total_generation_seconds += seconds
                        retry = dict(zip(retry_index, second, strict=True))
                    for i, (row, generated) in enumerate(zip(batch, first, strict=True)):
                        final = retry.get(i, generated)
                        calls = [generated] + ([retry[i]] if i in retry else [])
                        counts['samples'] += 1; counts['calls'] += len(calls); counts['retries'] += int(i in retry)
                        counts['input_tokens'] += sum(x['input_tokens'] for x in calls)
                        counts['output_tokens'] += sum(x['output_tokens'] for x in calls)
                        counts['outputs_hit_limit'] += int(final['hit_output_limit'])
                        counts['initial_check_' + statuses[i]] += 1
                        record = {'sample_id': row['sample_id'], 'response': final['text'],
                                  'first_response': generated['text'], 'public_check_status': statuses[i],
                                  'public_check_feedback': feedbacks[i], 'retry_used': i in retry,
                                  'calls': [{k: v for k, v in call.items() if k != 'text'} for call in calls]}
                        out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                    out.flush()
                    if counts['samples'] % 100 == 0:
                        print('MATCHED_GENERATION_PROGRESS', args.mode, op, counts['samples'], '/', len(public), flush=True)
                if use_adapter:
                    model = model.unload()
                    model.eval()
        if counts['samples'] != len(public):
            raise ValueError('incomplete development generation')
        report = {'status': 'complete', 'mode': args.mode, 'view': args.view, 'split': 'candidate_validation',
                  'counts': dict(counts), 'data_sha256': sha(source), 'data_manifest_sha256': sha(manifest_path),
                  'rewording_sha256': sha(REWORDING) if args.view == 'reworded' else None,
                  'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                  'prediction_sha256': sha(dest / 'predictions.jsonl'), 'generation_max_new_tokens': limit,
                  'batch_size': batch_size, 'decoding': 'greedy', 'generation_seconds_batched': total_generation_seconds,
                  'elapsed_including_load_seconds': time.monotonic() - started,
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3,
                  'limitations': ['Skill checks only public input and supported formats or public code tests.',
                      'Public checks can be unavailable and do not verify semantic reasoning.',
                      'Span modes use the ordinary SFT Produce adapter because no narrow Produce focus span is defined.',
                      'Candidates, references and rewording equivalence are not fully human-reviewed; final test is not read.',
                      'Reworded instructions cover familiar task families and preserve their output contracts.',
                      'Batched elapsed time is not an individual latency measurement.']}
        (dest / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('MATCHED_GENERATION_COMPLETE', args.mode, json.dumps(dict(counts)), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
