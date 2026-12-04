#!/usr/bin/env python3
"""Repeat the trace with the proposal placed before the common task material."""
from copy import deepcopy
from pathlib import Path
import json

from transformers import AutoTokenizer
import paired_activation_patch as trace

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_process_reordered_patch_v0_1.json'


def reorder(row, tokenizer):
    old = row['prompt']
    spans = row['input_spans']
    if len([x for x in spans if x['role'] == 'candidate_response']) != 1:
        raise ValueError('expected one proposal span')
    if not spans or spans[0]['role'] != 'task_instruction':
        raise ValueError('expected instruction as first span')
    cursor = 0
    parts = []
    for span in spans:
        if span['start'] != cursor or span['end'] <= cursor:
            raise ValueError('input spans do not cover prompt contiguously')
        parts.append((span, old[span['start']:span['end']]))
        cursor = span['end']
    if cursor != len(old):
        raise ValueError('input span coverage incomplete')
    proposal = [part for part in parts if part[0]['role'] == 'candidate_response'][0]
    parts = [parts[0], proposal] + [p for p in parts[1:] if p[0]['role'] != 'candidate_response']
    revised = deepcopy(row)
    revised['prompt'] = ''.join(text for _, text in parts)
    revised['input_spans'] = []
    cursor = 0
    for span, text in parts:
        new = dict(span, start=cursor, end=cursor + len(text))
        revised['input_spans'].append(new)
        cursor += len(text)
    chat = tokenizer.apply_chat_template([{'role': 'user', 'content': revised['prompt']}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(chat, add_special_tokens=False)['input_ids']
    orig = row['tokenized']
    target_ids = orig['input_ids'][orig['prompt_length']:]
    revised['tokenized'] = {'input_ids': prompt_ids + target_ids, 'prompt_length': len(prompt_ids)}
    return revised


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
    original_loader = trace.load_pairs
    def load_reordered(c):
        pairs, source = original_loader(c)
        for pair in pairs:
            pair['source'] = reorder(pair['source'], tokenizer)
            pair['target'] = reorder(pair['target'], tokenizer)
        return pairs, source
    trace.CONFIG = CONFIG
    trace.load_pairs = load_reordered
    trace.main()
    out = ROOT / cfg['output_directory'] / 'main'
    trace.write_json(out / 'reordering_manifest.json', {
        'description': 'Move candidate_response immediately after task_instruction; preserve its text and all other prompt pieces.',
        'wrapper_sha256': trace.digest(Path(__file__)),
        'base_trace_sha256': trace.digest(Path(trace.__file__)),
        'config_sha256': trace.digest(CONFIG),
        'tokenizer_sha256': trace.digest(ROOT / cfg['model'] / 'tokenizer.json'),
        'caveat': 'The same exploratory development groups are reused; prompt order may change task difficulty.'})


if __name__ == '__main__':
    main()
