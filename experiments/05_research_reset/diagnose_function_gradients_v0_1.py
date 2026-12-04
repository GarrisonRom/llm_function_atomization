#!/usr/bin/env python3
"""Exploratory same-checkpoint LoRA-gradient diagnostics for output roles.

No optimizer step, model write, final-test read, or role-weighted training occurs.
All reported pairwise similarities are within one checkpoint/parameter basis.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common

CONFIG = ROOT / 'configs/training/scm_method_factorial_v0_1.json'
SCM = ROOT / 'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'
ANNOTATIONS = ROOT / 'outputs/experiments/research_reset_v0_1/function_spans_candidate_v0_1'
CONTRACT = (
    ('produce', 'number'), ('produce', 'span'),
    ('judge', 'anli_label_only'), ('judge', 'table_judge'),
    ('choose', 'mcq'), ('choose', 'table_choice'),
    ('change', 'python'), ('change', 'redact'),
)
FOCUS_ROLES = {
    'produce': {'answer_candidate'},
    'judge': {'conclusion_label', 'evidence_locator', 'evidence_value'},
    'choose': {'selection_candidate', 'abstention_candidate'},
    'change': {'modified_candidate'},
}
STATES = ((20261117, 0), (20261117, 512), (20261117, 1024))
SAMPLE_PER_CONTRACT = 4
SAMPLE_SEED = 20261117


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def vectorize(grads, params):
    pieces = []
    for grad, param in zip(grads, params, strict=True):
        value = torch.zeros_like(param, dtype=torch.float32, device='cpu') if grad is None else grad.detach().to(device='cpu', dtype=torch.float32)
        pieces.append(value.reshape(-1))
    vector = torch.cat(pieces)
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('non-finite gradient')
    return vector


def cosine(a, b):
    aa, bb = float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b))
    if aa <= 1e-20 or bb <= 1e-20:
        return None
    return max(-1.0, min(1.0, float(torch.dot(a, b)) / (aa * bb)))


def describe(values):
    vals = [v for v in values if v is not None]
    return {'count': len(vals), 'missing_zero_norm': len(values) - len(vals),
            'mean': statistics.mean(vals) if vals else None,
            'median': statistics.median(vals) if vals else None,
            'min': min(vals) if vals else None, 'max': max(vals) if vals else None}


def select_rows(rows, annotations):
    by_id = {row['sample_id']: row for row in rows}
    anno = {row['sample_id']: row for row in annotations}
    if len(by_id) != len(rows) or len(anno) != len(annotations) or set(by_id) != set(anno):
        raise ValueError('training and annotation IDs mismatch')
    randomizer = random.Random(SAMPLE_SEED)
    groups_seen = set()
    picked = []
    for op, task in CONTRACT:
        candidates = [r for r in rows if r['operation'] == op and r['task_kind'] == task]
        candidates.sort(key=lambda x: x['sample_id'])
        randomizer.shuffle(candidates)
        chosen = []
        for row in candidates:
            annotation = anno[row['sample_id']]
            groups = set(row.get('group_keys') or [])
            if not groups or groups & groups_seen:
                continue
            if not any(role in FOCUS_ROLES[op] for role in annotation['token_roles']):
                continue
            chosen.append((row, annotation))
            groups_seen.update(groups)
            if len(chosen) == SAMPLE_PER_CONTRACT:
                break
        if len(chosen) != SAMPLE_PER_CONTRACT:
            raise ValueError('insufficient disjoint groups for ' + op + '/' + task)
        picked.extend(chosen)
    return picked


def pair_summaries(records, vectors, field):
    matrix = {}
    groups = collections.defaultdict(list)
    operations = ('produce', 'judge', 'choose', 'change')
    for i, left in enumerate(records):
        for j in range(i + 1, len(records)):
            right = records[j]
            value = cosine(vectors[left['sample_id']][field], vectors[right['sample_id']][field])
            op1, op2 = sorted((left['operation'], right['operation']))
            groups[('operation', op1 + '/' + op2)].append(value)
            if left['operation'] == right['operation']:
                label = 'same_task' if left['task_kind'] == right['task_kind'] else 'different_task'
                groups[('within_operation', left['operation'] + '/' + label)].append(value)
    for (kind, key), vals in sorted(groups.items()):
        matrix.setdefault(kind, {})[key] = describe(vals)
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT / destination
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    data_dir = ROOT / cfg['data_directory']
    source = data_dir / 'mixed_candidate_train.jsonl'
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf8'))
    annotation_summary = json.loads((ANNOTATIONS / 'summary.json').read_text(encoding='utf8'))
    anno_path = ANNOTATIONS / 'annotations.jsonl'
    if (manifest['sample_sha256'] != sha(source) or annotation_summary['source_sha256'] != sha(source) or
            annotation_summary['annotation_sha256'] != sha(anno_path) or
            annotation_summary['config_sha256'] != sha(CONFIG)):
        raise ValueError('source or annotation provenance mismatch')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    for filename, expected in annotation_summary['tokenizer_file_sha256'].items():
        if sha(ROOT / cfg['model'] / filename) != expected:
            raise ValueError('tokenizer changed: ' + filename)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    selected = select_rows(read_jsonl(source), read_jsonl(anno_path))
    partial.mkdir(parents=True)
    started = time.perf_counter()
    report = {'status': 'running', 'source_sha256': sha(source), 'annotation_sha256': sha(anno_path),
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'sampling_seed': SAMPLE_SEED, 'per_task': SAMPLE_PER_CONTRACT,
              'samples': [], 'states': {}, 'focus_roles': {k: sorted(v) for k, v in FOCUS_ROLES.items()},
              'limitations': [
                  '32 training samples selected by known disjoint group keys; no claim of population representativeness.',
                  'Different operations still differ by task, answer vocabulary, language, source, and output format.',
                  'Only Q/V LoRA parameter gradients at a common state are compared, not gradients of all model weights.',
                  'Gradients are computed on frozen reference targets; answer-only tasks do not expose reasoning.',
                  'Candidate role labels are rule-derived and unreviewed; boundary-crossing tokens are excluded from role spans.',
                  'Produce and MCQ focus spans cover almost the entire answer, excluding EOS.',
                  'One training seed and three checkpoints do not establish cross-seed reproducibility.',
                  'Each cosine is descriptive and not evidence of causal mechanism or correct task behavior.',
                  'Dropout disabled for diagnosis; no optimizer update was performed.',
              ]}
    for row, ann in selected:
        ids = tokenizer.encode(row['target'], add_special_tokens=False)
        if len(ids) != len(ann['token_roles']):
            raise ValueError('target token alignment mismatch: ' + row['sample_id'])
        focus_n = sum(role in FOCUS_ROLES[row['operation']] for role in ann['token_roles'])
        report['samples'].append({'sample_id': row['sample_id'], 'operation': row['operation'],
            'task_kind': row['task_kind'], 'language': row['language'],
            'source_dataset': row['source']['dataset_id'], 'group_keys': row['group_keys'],
            'target_token_count_excluding_eos': len(ids), 'focus_tokens': focus_n,
            'unknown_or_ambiguous_tokens': sum(role in ('unknown', 'ambiguous') for role in ann['token_roles'])})
    for seed, step in STATES:
        name = f'token_clip_seed{seed}'
        training = json.loads((SCM / 'adapters' / name / 'result.json').read_text(encoding='utf8'))
        cp = SCM / 'adapters' / name / 'checkpoints' / f'step_{step:04d}'
        metadata = json.loads((cp / 'metadata.json').read_text(encoding='utf8'))
        if training['status'] != 'complete' or training['data_sha256'] != sha(source) or metadata['step'] != step:
            raise ValueError('checkpoint provenance mismatch: ' + name)
        checkpoint_sha = sha(cp / 'adapter' / 'adapter_model.safetensors')
        base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, cp / 'adapter', is_trainable=True).eval()
        names, params = zip(*[(name, param) for name, param in model.named_parameters() if param.requires_grad])
        if not params or any('.q_proj.' not in name and '.v_proj.' not in name for name in names):
            raise ValueError('unexpected trainable parameters')
        vectors, per_sample = {}, []
        for row, ann in selected:
            encoded = common.tokenized(tokenizer, row, row['target'], cfg['limits'])
            prompt_n = encoded['prompt_len']
            target_ids = tokenizer.encode(row['target'], add_special_tokens=False)
            if encoded['input_ids'][prompt_n:] != target_ids + [tokenizer.eos_token_id]:
                raise ValueError('target and training tokenization differ')
            inputs = torch.tensor([encoded['input_ids']], dtype=torch.long, device='cuda')
            labels = torch.tensor(encoded['input_ids'][prompt_n:], dtype=torch.long, device='cuda')
            focus_mask = torch.tensor([role in FOCUS_ROLES[row['operation']] for role in ann['token_roles']] + [False],
                                      dtype=torch.bool, device='cuda')
            with torch.enable_grad():
                logits = model(input_ids=inputs, use_cache=False).logits[0, prompt_n-1:prompt_n-1+len(labels), :].float()
                losses = F.cross_entropy(logits, labels, reduction='none')
                full = losses.mean()
                focus = losses[focus_mask].mean()
                if not bool(torch.isfinite(full) and torch.isfinite(focus)):
                    raise ValueError('non-finite loss')
                grads_full = torch.autograd.grad(full, params, retain_graph=True, allow_unused=True)
                vec_full = vectorize(grads_full, params)
                del grads_full
                grads_focus = torch.autograd.grad(focus, params, retain_graph=False, allow_unused=True)
                vec_focus = vectorize(grads_focus, params)
                del grads_focus, logits, losses, inputs, labels, focus_mask
            vectors[row['sample_id']] = {'full': vec_full, 'focus': vec_focus}
            per_sample.append({'sample_id': row['sample_id'], 'full_loss': float(full.detach().cpu()),
                               'focus_loss': float(focus.detach().cpu()),
                               'full_grad_l2': float(torch.linalg.vector_norm(vec_full)),
                               'focus_grad_l2': float(torch.linalg.vector_norm(vec_focus)),
                               'full_focus_cosine': cosine(vec_full, vec_focus)})
            del full, focus
        state = {'checkpoint_sha256': checkpoint_sha, 'training_result_sha256': sha(SCM / 'adapters' / name / 'result.json'),
                 'trainable_parameters': sum(p.numel() for p in params), 'per_sample': per_sample,
                 'full': pair_summaries(report['samples'], vectors, 'full'),
                 'focus': pair_summaries(report['samples'], vectors, 'focus')}
        key = f'seed{seed}_step{step:04d}'
        report['states'][key] = state
        print('FUNCTION_GRADIENT_STATE_COMPLETE', key, 'samples', len(selected),
              'elapsed_seconds', round(time.perf_counter() - started, 1), flush=True)
        del vectors, params, model, base
        gc.collect()
        torch.cuda.empty_cache()
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter() - started,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                   'transformers': transformers.__version__, 'peft': peft.__version__})
    result = partial / 'summary.json'
    result.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('FUNCTION_GRADIENT_DIAGNOSTIC_COMPLETE', str(destination), sha(destination / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
