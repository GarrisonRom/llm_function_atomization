#!/usr/bin/env python3
"""Single-seed local interventions on functional span-gradient alignment.

Compares one optimizer step from the exact same checkpoint and AdamW state.
All branches use the same training samples and full target-token SFT gradients.
No stored model, optimizer state, final test, or prior result is modified.
"""
from __future__ import annotations

import argparse
import collections
import copy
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

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_function_gradients_v0_1 as diag

CONFIG = diag.CONFIG
SCM = diag.SCM
ANNOTATIONS = diag.ANNOTATIONS
SEED = 20261117
STEPS = (0, 512, 1024)
SAMPLE_SEED = 20261120
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def source_groups(row):
    return set(row.get('group_keys') or [])


def select_groups(train, annotations, dev, tokenizer, limits):
    rng = random.Random(SAMPLE_SEED)
    ann = {r['sample_id']: r for r in annotations}
    if len(ann) != len(annotations):
        raise ValueError('duplicate annotation ID')
    groups_seen = set()
    chosen = {'reference': [], 'update0': [], 'update1': [], 'probe': []}
    for role in ('reference', 'update0', 'update1', 'probe'):
        for op, task in diag.CONTRACT:
            pool = dev if role == 'probe' else train
            candidates = [r for r in pool if r['operation'] == op and r['task_kind'] == task]
            candidates.sort(key=lambda row: row['sample_id'])
            rng.shuffle(candidates)
            selected = []
            for row in candidates:
                groups = source_groups(row)
                if not groups or groups & groups_seen:
                    continue
                try:
                    common.tokenized(tokenizer, row, row['target'], limits)
                except ValueError:
                    continue
                annotation = ann.get(row['sample_id']) if role != 'probe' else None
                if role != 'probe' and (annotation is None or not any(
                        x in diag.FOCUS_ROLES[op] for x in annotation['token_roles'])):
                    continue
                selected.append((row, annotation))
                groups_seen.update(groups)
                if len(selected) == 2:
                    break
            if len(selected) != 2:
                raise ValueError(f'insufficient disjoint eligible samples for {role}/{op}/{task}')
            chosen[role].extend(selected)
    return chosen


def target_tensors(row, tokenizer, cfg):
    encoded = common.tokenized(tokenizer, row, row['target'], cfg['limits'])
    prompt_n = encoded['prompt_len']
    target_ids = tokenizer.encode(row['target'], add_special_tokens=False)
    if encoded['input_ids'][prompt_n:] != target_ids + [tokenizer.eos_token_id]:
        raise ValueError('target tokenization mismatch')
    inputs = torch.tensor([encoded['input_ids']], dtype=torch.long, device='cuda')
    labels = torch.tensor(encoded['input_ids'][prompt_n:], dtype=torch.long, device='cuda')
    return inputs, labels, prompt_n, target_ids


def forward_losses(model, row, tokenizer, cfg):
    inputs, labels, prompt_n, target_ids = target_tensors(row, tokenizer, cfg)
    logits = model(input_ids=inputs, use_cache=False).logits[0, prompt_n-1:prompt_n-1+len(labels), :].float()
    return F.cross_entropy(logits, labels, reduction='none'), target_ids


def get_gradients(model, params, row, annotation, tokenizer, cfg, need_full):
    losses, ids = forward_losses(model, row, tokenizer, cfg)
    roles = annotation['token_roles']
    if len(roles) != len(ids):
        raise ValueError('candidate span/token count mismatch')
    mask = torch.tensor([role in diag.FOCUS_ROLES[row['operation']] for role in roles] + [False],
                        device='cuda', dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError('missing selected role')
    focus = losses[mask].mean()
    full = losses.mean()
    focus_grad = diag.vectorize(torch.autograd.grad(focus, params, retain_graph=need_full, allow_unused=True), params)
    full_grad = diag.vectorize(torch.autograd.grad(full, params, allow_unused=True), params) if need_full else None
    if not bool(torch.isfinite(focus) and torch.isfinite(full)):
        raise ValueError('non-finite loss')
    return focus_grad, full_grad


def mean(values):
    return statistics.mean(values) if values else None


def evaluate(model, probes, tokenizer, cfg):
    groups = collections.defaultdict(list)
    per_sample = {}
    with torch.inference_mode():
        for row, _ in probes:
            losses, _ = forward_losses(model, row, tokenizer, cfg)
            nll = float(losses.mean().item())
            if not math.isfinite(nll):
                raise ValueError('non-finite probe NLL')
            groups[row['operation']].append(nll)
            groups[row['operation'] + '/' + row['task_kind']].append(nll)
            per_sample[row['sample_id']] = nll
    return {'groups': {k: {'mean_sample_nll': mean(v), 'n': len(v)} for k, v in sorted(groups.items())},
            'per_sample_nll': per_sample}


def assign_vector(params, vector):
    offset = 0
    for param in params:
        n = param.numel()
        param.grad = vector[offset:offset+n].reshape(param.shape).to(device=param.device, dtype=param.dtype).clone()
        offset += n
    if offset != vector.numel():
        raise ValueError('gradient vector parameter mismatch')


def batch_gradient(records, weights):
    result = torch.zeros_like(records[0]['gradient'])
    for op in OPS:
        items = [x for x in records if x['operation'] == op]
        denom = sum(weights[x['sample_id']] for x in items)
        if not items or denom <= 0:
            raise ValueError('invalid within-function normalization')
        for item in items:
            result.add_(item['gradient'], alpha=weights[item['sample_id']] / denom / len(OPS))
    return result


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
    data = ROOT / cfg['data_directory']
    train_path = data / 'mixed_candidate_train.jsonl'
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    ann_path = ANNOTATIONS / 'annotations.jsonl'
    ann_summary = json.loads((ANNOTATIONS / 'summary.json').read_text(encoding='utf8'))
    if (sha(train_path) != manifest['sample_sha256'] or ann_summary['source_sha256'] != sha(train_path)
            or ann_summary['annotation_sha256'] != sha(ann_path) or ann_summary['config_sha256'] != sha(CONFIG)):
        raise ValueError('training/annotation provenance mismatch')
    train = read_jsonl(train_path)
    annotations = read_jsonl(ann_path)
    dev = []
    for op in OPS:
        path = data / f'{op}_candidate_validation.jsonl'
        if sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('candidate dev checksum mismatch')
        dev.extend(read_jsonl(path))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    for filename, expected in ann_summary['tokenizer_file_sha256'].items():
        if sha(ROOT / cfg['model'] / filename) != expected:
            raise ValueError('tokenizer changed: ' + filename)
    selected = select_groups(train, annotations, dev, tokenizer, cfg['limits'])
    partial.mkdir(parents=True)
    start = time.perf_counter()
    report = {'status': 'running', 'config_sha256': sha(CONFIG), 'data_sha256': sha(train_path),
              'annotation_sha256': sha(ann_path), 'script_sha256': sha(Path(__file__)),
              'diagnostic_script_sha256': sha(Path(diag.__file__)),
              'selection_seed': SAMPLE_SEED, 'model_training_seed': SEED,
              'reference_count': len(selected['reference']), 'update_batch_size': len(selected['update0']),
              'probe_count': len(selected['probe']),
              'samples': {k: [{'sample_id': row['sample_id'], 'operation': row['operation'],
                  'task_kind': row['task_kind'], 'language': row['language'], 'group_keys': row['group_keys'],
                  'source_dataset': row['source']['dataset_id']} for row, _ in value] for k, value in selected.items()},
              'states': {}, 'limitations': [
                  'One seed, three checkpoints and two local steps per checkpoint; no completed new training runs.',
                  'Held-out candidate-development NLL is only a local diagnostic; no generation quality test is implied.',
                  'Reference/update/probe known group keys do not overlap, but unknown duplicates may remain.',
                  'Original model may already have seen reference and update examples during prior training.',
                  'Role labels are automatic unreviewed candidates, not proven function-specific tokens.',
                  'Dropout is disabled; global gradient clipping threshold and AdamW state match across branches.',
                  'Direction weighting also changes update magnitude and uses extra gradient computation.',
                  'Norm-matched gradient before clipping does not guarantee matched actual AdamW update norms.',
                  'A local held-out loss difference does not establish a causal mediator or generalization.'
              ]}
    for step in STEPS:
        cp = SCM / 'adapters' / f'token_clip_seed{SEED}' / 'checkpoints' / f'step_{step:04d}'
        metadata = json.loads((cp / 'metadata.json').read_text(encoding='utf8'))
        saved = torch.load(cp / 'optimizer_rng.pt', map_location='cpu', weights_only=True)
        if metadata['step'] != step or saved['step'] != step or saved['seed'] != SEED:
            raise ValueError('checkpoint metadata mismatch')
        base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, cp / 'adapter', is_trainable=True).eval()
        pairs = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not pairs or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in pairs):
            raise ValueError('unexpected trainable parameters')
        params = [p for _, p in pairs]
        original = [p.detach().clone() for p in params]
        probe_before = evaluate(model, selected['probe'], tokenizer, cfg)
        references = collections.defaultdict(list)
        zero_reference_count = 0
        for row, annotation in selected['reference']:
            focus, _ = get_gradients(model, params, row, annotation, tokenizer, cfg, need_full=False)
            norm = float(torch.linalg.vector_norm(focus))
            if norm <= 1e-20:
                zero_reference_count += 1
            else:
                references[row['operation']].append(focus / norm)
        refs = {op: torch.stack(references[op]).mean(dim=0) if references[op] else None for op in OPS}
        state = {'checkpoint_adapter_sha256': sha(cp / 'adapter' / 'adapter_model.safetensors'),
                 'checkpoint_optimizer_sha256': sha(cp / 'optimizer_rng.pt'),
                 'baseline_probe': probe_before, 'zero_reference_count': zero_reference_count, 'batches': {}}
        for batch_index in (0, 1):
            samples = selected[f'update{batch_index}']
            records = []
            weights = {}
            for row, ann in samples:
                focus, full = get_gradients(model, params, row, ann, tokenizer, cfg, need_full=True)
                ref = refs[row['operation']]
                cos = diag.cosine(focus, ref) if ref is not None else None
                weights[row['sample_id']] = 1.0 + 0.5 * cos if cos is not None else 1.0
                records.append({'sample_id': row['sample_id'], 'operation': row['operation'],
                                'task_kind': row['task_kind'], 'alignment': cos, 'gradient': full})
            shuffled = dict(weights)
            rng = random.Random(SAMPLE_SEED + step * 10 + batch_index)
            for op in OPS:
                ids = [x['sample_id'] for x in records if x['operation'] == op]
                values = [weights[x] for x in ids]
                rng.shuffle(values)
                for sample_id, value in zip(ids, values, strict=True):
                    shuffled[sample_id] = value
            plain = {r['sample_id']: 1.0 for r in records}
            vectors = {'ordinary_sft': batch_gradient(records, plain),
                       'aligned_weight': batch_gradient(records, weights),
                       'shuffled_weight': batch_gradient(records, shuffled)}
            norm_plain = float(torch.linalg.vector_norm(vectors['ordinary_sft']))
            norm_aligned = float(torch.linalg.vector_norm(vectors['aligned_weight']))
            if norm_plain <= 1e-20 or norm_aligned <= 1e-20:
                raise ValueError('cannot norm-match zero gradient')
            vectors['aligned_norm_matched'] = vectors['aligned_weight'] * (norm_plain / norm_aligned)
            batch = {'sample_weights': {r['sample_id']: {'operation': r['operation'], 'task_kind': r['task_kind'],
                        'alignment': r['alignment'], 'weight': weights[r['sample_id']],
                        'shuffled_weight': shuffled[r['sample_id']]} for r in records}, 'branches': {}}
            for branch in ('ordinary_sft', 'aligned_weight', 'shuffled_weight', 'aligned_norm_matched'):
                with torch.no_grad():
                    for p, old in zip(params, original, strict=True):
                        p.copy_(old)
                optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
                optimizer.load_state_dict(copy.deepcopy(saved['optimizer_state_dict']))
                assign_vector(params, vectors[branch])
                preclip = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
                optimizer.step()
                deltas = torch.cat([(p.detach() - old).float().cpu().reshape(-1)
                                    for p, old in zip(params, original, strict=True)])
                after = evaluate(model, selected['probe'], tokenizer, cfg)
                batch['branches'][branch] = {'preclip_grad_l2': preclip,
                    'clip_scale': min(1.0, cfg['clip_threshold'] / (preclip + 1e-6)),
                    'actual_update_l2': float(torch.linalg.vector_norm(deltas)),
                    'gradient_cosine_to_ordinary': diag.cosine(vectors['ordinary_sft'], vectors[branch]),
                    'probe': after}
                del optimizer, deltas
            with torch.no_grad():
                for p, old in zip(params, original, strict=True):
                    p.copy_(old)
            state['batches'][str(batch_index)] = batch
            print('FUNCTION_GRADIENT_INTERVENTION_BATCH_COMPLETE', step, batch_index,
                  'elapsed_seconds', round(time.perf_counter() - start, 1), flush=True)
            del records, vectors
        report['states'][f'step{step:04d}'] = state
        del refs, references, params, model, base, original
        gc.collect()
        torch.cuda.empty_cache()
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter() - start,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('FUNCTION_GRADIENT_INTERVENTION_COMPLETE', str(destination), sha(destination / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
