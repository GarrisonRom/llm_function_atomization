#!/usr/bin/env python3
"""Same-checkpoint, content-preserving MCQ option-swap gradient diagnostic.

For each frozen training example, compare an option swap between incorrect
choices (the correct ID stays fixed) with a swap that moves the correct choice to
another ID. The correct option text is preserved. No optimizer step occurs.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_function_gradients_v0_1 as diag

BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
DEST = BASE / 'audits/mcq_label_permutation_v0_1'
SCM = ROOT / 'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'
CONFIG = ROOT / 'configs/training/function_gradient_weighting_v0_2.json'
SEED = 20261123
PER_LABEL = 8
LABELS = ('A', 'B', 'C', 'D')


def sha(path):
    return common.digest(path)


def read(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_candidates(row):
    marker = '\nCandidates:\n'
    if marker not in row['instruction'] or row['context'].get('ids') != list(LABELS):
        return None
    prefix, choices = row['instruction'].rsplit(marker, 1)
    lines = choices.splitlines()
    if len(lines) != 4:
        return None
    parsed = {}
    for line in lines:
        match = re.fullmatch(r'([A-D]): (.+)', line)
        if not match or match.group(1) in parsed:
            return None
        parsed[match.group(1)] = match.group(2)
    answer = row['target'].strip()
    if set(parsed) != set(LABELS) or answer not in LABELS or row['context'].get('answer') != answer:
        return None
    if len(set(parsed.values())) != 4:
        return None
    return prefix, parsed, answer


def variant(row, parsed, swap, answer):
    prefix, choices, original_answer = parsed
    choices = dict(choices)
    left, right = swap
    choices[left], choices[right] = choices[right], choices[left]
    if choices[answer] != parsed[1][original_answer]:
        raise ValueError('correct option text was not preserved')
    clone = dict(row)
    clone['instruction'] = prefix + '\nCandidates:\n' + '\n'.join(label + ': ' + choices[label] for label in LABELS)
    clone['target'] = answer
    return clone


def selected_rows(rows, tokenizer, limits):
    rng = random.Random(SEED)
    seen, selected = set(), []
    for label in LABELS:
        candidates = [row for row in rows if row['task_kind'] == 'mcq' and row['target'].strip() == label]
        candidates.sort(key=lambda row: row['sample_id'])
        rng.shuffle(candidates)
        chosen = []
        for row in candidates:
            keys = set(row.get('group_keys') or [])
            parsed = parse_candidates(row)
            if not keys or keys & seen or parsed is None:
                continue
            wrong = [x for x in LABELS if x != label]
            same = variant(row, parsed, (wrong[0], wrong[1]), label)
            moved_label = wrong[0]
            moved = variant(row, parsed, (label, moved_label), moved_label)
            try:
                for r in (row, same, moved):
                    enc = common.tokenized(tokenizer, r, r['target'], limits)
                    if len(enc['input_ids']) - enc['prompt_len'] != 2:
                        raise ValueError('expected one label token plus EOS')
            except ValueError:
                continue
            seen.update(keys)
            chosen.append((row, same, moved, wrong[0], wrong[1]))
            if len(chosen) == PER_LABEL:
                break
        if len(chosen) != PER_LABEL:
            raise ValueError('insufficient disjoint examples for ' + label)
        selected.extend(chosen)
    return selected


def gradient(model, params, tokenizer, row, limits):
    enc = common.tokenized(tokenizer, row, row['target'], limits)
    inputs = torch.tensor([enc['input_ids']], dtype=torch.long, device='cuda')
    prompt = enc['prompt_len']
    target = torch.tensor([enc['input_ids'][prompt]], dtype=torch.long, device='cuda')
    logits = model(input_ids=inputs, use_cache=False).logits[0, prompt-1:prompt, :].float()
    loss = F.cross_entropy(logits, target, reduction='mean')
    if not bool(torch.isfinite(loss)):
        raise ValueError('non-finite label loss')
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    vector = diag.vectorize(grads, params)
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('non-finite gradient')
    return vector, float(loss.detach().cpu())


def stats(values):
    values = [x for x in values if x is not None]
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    manifest = json.loads((BASE / 'data/manifest.json').read_text(encoding='utf8'))
    source = BASE / 'data/train.jsonl'
    if manifest['config_sha256'] != sha(CONFIG) or manifest['train_sha256'] != sha(source):
        raise ValueError('training manifest mismatch')
    for name, expected in manifest['tokenizer_file_sha256'].items():
        if sha(ROOT / cfg['model'] / name) != expected:
            raise ValueError('tokenizer changed')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    selected = selected_rows(read(source), tokenizer, cfg['limits'])
    checkpoint = SCM / 'adapters/token_clip_seed20261117/checkpoints/step_0512/adapter'
    original_train_result = json.loads((checkpoint.parents[2] / 'result.json').read_text(encoding='utf8'))
    if (original_train_result['status'] != 'complete'
            or original_train_result['data_sha256'] != manifest['source_sha256']):
        raise ValueError('checkpoint provenance mismatch')
    DEST.mkdir(parents=True)
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=True).eval()
    names, params = zip(*[(name, param) for name, param in model.named_parameters() if param.requires_grad])
    if not params or any('.q_proj.' not in name and '.v_proj.' not in name for name in names):
        raise ValueError('unexpected trainable parameters')
    records = []
    for row, same, moved, wrong0, wrong1 in selected:
        original_grad, original_loss = gradient(model, params, tokenizer, row, cfg['limits'])
        same_grad, same_loss = gradient(model, params, tokenizer, same, cfg['limits'])
        moved_grad, moved_loss = gradient(model, params, tokenizer, moved, cfg['limits'])
        same_cos = diag.cosine(original_grad, same_grad)
        moved_cos = diag.cosine(original_grad, moved_grad)
        records.append({'sample_id': row['sample_id'], 'group_keys': row['group_keys'],
            'source_dataset': row['source']['dataset_id'], 'language': row['language'],
            'original_label': row['target'], 'same_label_control': same['target'], 'moved_label': moved['target'],
            'same_label_wrong_options_swapped': [wrong0, wrong1],
            'moved_label_options_swapped': [row['target'], moved['target']],
            'correct_choice_text_preserved': True, 'original_label_loss': original_loss,
            'same_label_loss': same_loss, 'moved_label_loss': moved_loss,
            'cosine_original_vs_same_label_swap': same_cos,
            'cosine_original_vs_moved_label_swap': moved_cos,
            'difference_same_minus_moved': same_cos - moved_cos if same_cos is not None and moved_cos is not None else None})
    groups = collections.defaultdict(list)
    for rec in records:
        for key in ('all', 'answer_label:' + rec['original_label'], 'source:' + rec['source_dataset']):
            groups[key].append(rec)
    summary = {key: {'samples': len(recs),
        'same_label_cosine': stats([r['cosine_original_vs_same_label_swap'] for r in recs]),
        'moved_label_cosine': stats([r['cosine_original_vs_moved_label_swap'] for r in recs]),
        'paired_cosine_difference': stats([r['difference_same_minus_moved'] for r in recs])}
        for key, recs in sorted(groups.items())}
    report = {'status': 'complete', 'sampling_seed': SEED, 'samples': len(records), 'per_answer_label': PER_LABEL,
        'checkpoint': 'SCM token_clip seed20261117 step0512; prior full-source training may have seen samples',
        'checkpoint_sha256': sha(checkpoint / 'adapter_model.safetensors'), 'training_data_sha256': sha(source),
        'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)), 'groups': summary, 'records': records,
        'elapsed_seconds': time.perf_counter()-start, 'gpu': torch.cuda.get_device_name(0),
        'limitations': ['Only 32 English MCQ-format training examples, one historical checkpoint and Q/V LoRA gradients.',
            'The modified input and target change jointly when the answer moves; this is not an output-token-only intervention.',
            'A correct option text is preserved according to source labels; labels and option semantics are not independently human reviewed.',
            'Same-label control and moved-label intervention swap different option pairs and might affect input salience differently.',
            'Pair observations share one model and are not independent training runs; no statistical significance claim.',
            'The historical checkpoint was trained on the original source, which includes these samples.',
            'Gradient similarities do not establish correctness, causal training mediation or generalize to all tasks.']}
    path = DEST / 'summary.json'
    with path.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print('MCQ_LABEL_PERMUTATION_COMPLETE', str(path), sha(path), flush=True)
    print('MCQ_LABEL_PERMUTATION_ALL', json.dumps(summary['all']), flush=True)


if __name__ == '__main__':
    main()
