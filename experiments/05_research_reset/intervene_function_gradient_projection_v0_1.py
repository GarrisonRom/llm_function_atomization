#!/usr/bin/env python3
"""Paired single-step gradient projections from existing SFT/AdamW states.

This is a local, single-seed diagnostic. It does not train a new adapter, alter
an existing checkpoint, evaluate the independent test set, or perform RL.
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import intervene_function_gradients_v0_1 as prior

diag = prior.diag
OPS = prior.OPS
SEED = prior.SEED
STEPS = prior.STEPS
SAMPLING_SEED = 20261124
RETAIN_ORTHOGONAL = 0.5


def select(train, annotations, dev, tokenizer, cfg):
    """Fix reference, four update batches and 64 distinct dev probes."""
    rng = random.Random(SAMPLING_SEED)
    ann = {r['sample_id']: r for r in annotations}
    if len(ann) != len(annotations):
        raise ValueError('duplicate annotation ID')
    seen = set()
    selected = {}
    for role, per_task in [('reference', 2), *[(f'update{i}', 2) for i in range(4)], ('probe', 8)]:
        selected[role] = []
        for op, task in diag.CONTRACT:
            candidates = sorted((r for r in (dev if role == 'probe' else train)
                                 if r['operation'] == op and r['task_kind'] == task),
                                key=lambda row: row['sample_id'])
            rng.shuffle(candidates)
            count = 0
            for row in candidates:
                groups = prior.source_groups(row)
                if not groups or groups & seen:
                    continue
                try:
                    prior.common.tokenized(tokenizer, row, row['target'], cfg['limits'])
                except ValueError:
                    continue
                annotation = ann.get(row['sample_id']) if role != 'probe' else None
                if role == 'reference' and (annotation is None or not any(
                        token in diag.FOCUS_ROLES[op] for token in annotation['token_roles'])):
                    continue
                if role.startswith('update') and annotation is None:
                    raise ValueError('missing update annotation')
                selected[role].append((row, annotation))
                seen.update(groups)
                count += 1
                if count == per_task:
                    break
            if count != per_task:
                raise ValueError(f'insufficient disjoint samples: {role}/{op}/{task}')
    return selected


def unit(vector):
    n = float(torch.linalg.vector_norm(vector))
    if not math.isfinite(n) or n <= 1e-20:
        raise ValueError('cannot normalize gradient')
    return vector / n


def full_gradient(model, params, row, tokenizer, cfg):
    losses, _ = prior.forward_losses(model, row, tokenizer, cfg)
    if not bool(torch.isfinite(losses).all()):
        raise ValueError('non-finite update loss')
    return diag.vectorize(torch.autograd.grad(losses.mean(), params, allow_unused=True), params)


def project_groups(groups, references, mapping):
    output = torch.zeros_like(next(iter(groups.values())))
    for op in OPS:
        g, r = groups[op], references[mapping[op]]
        parallel = torch.dot(g, r) * r
        output.add_(parallel + RETAIN_ORTHOGONAL * (g - parallel), alpha=1.0 / len(OPS))
    return output


def scale_norm(vector, target):
    return unit(vector) * float(torch.linalg.vector_norm(target))


def angle_matched_random(target, projected, random_seed):
    """Match projected vector's norm and angle to target using a random tangent."""
    norm = float(torch.linalg.vector_norm(target))
    direction = unit(target)
    cos = diag.cosine(target, projected)
    if cos is None:
        raise ValueError('zero vector in random control')
    generator = torch.Generator(device='cpu').manual_seed(random_seed)
    tangent = torch.randn(direction.shape, generator=generator, dtype=direction.dtype)
    tangent = unit(tangent - torch.dot(tangent, direction) * direction)
    return norm * (cos * direction + math.sqrt(max(0.0, 1.0 - cos * cos)) * tangent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    data = ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    train_path = data / 'mixed_candidate_train.jsonl'
    annotation_path = prior.ANNOTATIONS / 'annotations.jsonl'
    ann_summary = json.loads((prior.ANNOTATIONS / 'summary.json').read_text(encoding='utf8'))
    if (prior.sha(train_path) != manifest['sample_sha256']
            or ann_summary['source_sha256'] != prior.sha(train_path)
            or ann_summary['annotation_sha256'] != prior.sha(annotation_path)
            or ann_summary['config_sha256'] != prior.sha(prior.CONFIG)):
        raise ValueError('training or annotation provenance mismatch')
    dev = []
    for op in OPS:
        path = data / f'{op}_candidate_validation.jsonl'
        if prior.sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('development checksum mismatch')
        dev.extend(prior.read_jsonl(path))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    for name, expected in ann_summary['tokenizer_file_sha256'].items():
        if prior.sha(ROOT / cfg['model'] / name) != expected:
            raise ValueError('tokenizer changed: ' + name)
    chosen = select(prior.read_jsonl(train_path), prior.read_jsonl(annotation_path), dev, tokenizer, cfg)

    partial.mkdir(parents=True)
    started = time.perf_counter()
    report = {
        'status': 'running', 'training_seed': SEED, 'sampling_seed': SAMPLING_SEED,
        'retained_orthogonal_fraction': RETAIN_ORTHOGONAL,
        'data_sha256': prior.sha(train_path), 'annotation_sha256': prior.sha(annotation_path),
        'config_sha256': prior.sha(prior.CONFIG), 'script_sha256': prior.sha(Path(__file__)),
        'prior_script_sha256': prior.sha(Path(prior.__file__)),
        'samples': {role: [{'sample_id': row['sample_id'], 'operation': row['operation'],
            'task_kind': row['task_kind'], 'language': row['language'], 'group_keys': row['group_keys'],
            'source_dataset': row['source']['dataset_id']} for row, _ in items]
            for role, items in chosen.items()},
        'states': {},
        'limitations': [
            'One existing training seed, three checkpoints, four local one-step update batches each; no complete training.',
            'The same 64 candidate-development probes are reused across local interventions; differences are dependent.',
            'Fixed-reference NLL probes do not measure generated-answer quality or independent final-test performance.',
            'Known group keys are disjoint across selection roles; unknown near-duplicates can remain.',
            'Historical training may already have seen reference and update rows.',
            'Function span roles are heuristic and not independently human reviewed.',
            'Reference directions use only four examples per function and can reflect task, answer label, format, or content.',
            'Wrong-reference and isotropic random-tangent controls are not perfect semantic controls.',
            'Matching gradient norm before clipping does not ensure matching AdamW parameter-update norm or direction.',
            'Projection of a full-response operation gradient may suppress useful orthogonal components.',
            'One intervention strength, data selection, model, and local diagnostic do not establish a general causal mechanism.'
        ],
    }
    (partial / 'selection.json').write_text(json.dumps(report['samples'], ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    wrong_mapping = {op: OPS[(i + 1) % len(OPS)] for i, op in enumerate(OPS)}
    branches = ('ordinary_sft', 'matched_projection', 'wrong_reference_projection', 'random_tangent')

    for step in STEPS:
        cp = prior.SCM / 'adapters' / f'token_clip_seed{SEED}' / 'checkpoints' / f'step_{step:04d}'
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
        before = prior.evaluate(model, chosen['probe'], tokenizer, cfg)
        ref_groups = collections.defaultdict(list)
        for row, ann in chosen['reference']:
            focus, _ = prior.get_gradients(model, params, row, ann, tokenizer, cfg, need_full=False)
            ref_groups[row['operation']].append(unit(focus))
        refs = {op: unit(torch.stack(ref_groups[op]).mean(dim=0)) for op in OPS}
        state = {'checkpoint_adapter_sha256': prior.sha(cp / 'adapter' / 'adapter_model.safetensors'),
                 'checkpoint_optimizer_sha256': prior.sha(cp / 'optimizer_rng.pt'),
                 'baseline_probe': before, 'batches': {}}
        for batch_i in range(4):
            grouped = collections.defaultdict(list)
            for row, _ in chosen[f'update{batch_i}']:
                grouped[row['operation']].append(full_gradient(model, params, row, tokenizer, cfg))
            groups = {op: torch.stack(grouped[op]).mean(dim=0) for op in OPS}
            ordinary = torch.stack([groups[op] for op in OPS]).mean(dim=0)
            matched = scale_norm(project_groups(groups, refs, {op: op for op in OPS}), ordinary)
            wrong = scale_norm(project_groups(groups, refs, wrong_mapping), ordinary)
            tangent = angle_matched_random(ordinary, matched, SAMPLING_SEED + 10 * step + batch_i)
            vectors = dict(zip(branches, (ordinary, matched, wrong, tangent), strict=True))
            batch = {'operation_gradient_vs_reference_cosine': {op: diag.cosine(groups[op], refs[op]) for op in OPS},
                     'branches': {}}
            baseline_delta = None
            for branch in branches:
                with torch.no_grad():
                    for param, old in zip(params, original, strict=True):
                        param.copy_(old)
                optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
                optimizer.load_state_dict(copy.deepcopy(saved['optimizer_state_dict']))
                prior.assign_vector(params, vectors[branch])
                preclip = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
                optimizer.step()
                delta = torch.cat([(p.detach() - old).float().cpu().reshape(-1)
                                   for p, old in zip(params, original, strict=True)])
                if baseline_delta is None:
                    baseline_delta = delta.clone()
                after = prior.evaluate(model, chosen['probe'], tokenizer, cfg)
                batch['branches'][branch] = {
                    'preclip_grad_l2': preclip,
                    'gradient_cosine_to_ordinary': diag.cosine(ordinary, vectors[branch]),
                    'actual_update_l2': float(torch.linalg.vector_norm(delta)),
                    'actual_update_cosine_to_ordinary': diag.cosine(delta, baseline_delta),
                    'negative_actual_update_cosine_to_assigned_gradient': diag.cosine(-delta, vectors[branch]),
                    'probe': after,
                }
                del optimizer, delta
            with torch.no_grad():
                for param, old in zip(params, original, strict=True):
                    param.copy_(old)
            state['batches'][str(batch_i)] = batch
            print('PROJECTION_BATCH_COMPLETE', step, batch_i, round(time.perf_counter() - started, 1), flush=True)
            del groups, grouped, vectors, ordinary, matched, wrong, tangent, baseline_delta
        report['states'][f'step{step:04d}'] = state
        del refs, ref_groups, params, model, base, original
        gc.collect()
        torch.cuda.empty_cache()
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter() - started,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('PROJECTION_INTERVENTION_COMPLETE', str(dest), prior.sha(dest / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
