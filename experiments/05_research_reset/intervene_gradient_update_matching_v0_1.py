#!/usr/bin/env python3
"""Match single-step control geometry after AdamW, then score fresh dev probes."""
from __future__ import annotations

import argparse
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
import intervene_function_gradient_projection_v0_1 as old

prior = old.prior
diag = old.diag
OPS = old.OPS
STEPS = old.STEPS
SEED = old.SEED
PROBE_SEED = 20261125
CONTROL_SEED = 20261126
ALPHAS = (0.0, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def fresh_probes(dev, chosen, tokenizer, cfg):
    seen = set()
    for records in chosen.values():
        for row, _ in records:
            seen.update(prior.source_groups(row))
    rng = random.Random(PROBE_SEED)
    probes = []
    for op, task in diag.CONTRACT:
        pool = sorted((row for row in dev if row['operation'] == op and row['task_kind'] == task),
                      key=lambda row: row['sample_id'])
        rng.shuffle(pool)
        count = 0
        for row in pool:
            groups = prior.source_groups(row)
            if not groups or groups & seen:
                continue
            try:
                prior.common.tokenized(tokenizer, row, row['target'], cfg['limits'])
            except ValueError:
                continue
            probes.append((row, None))
            seen.update(groups)
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError('insufficient fresh candidate dev probes: ' + op + '/' + task)
    return probes


def angle(a, b):
    # Float64 reductions are needed when updates differ only slightly.
    a64, b64 = a.double(), b.double()
    denominator = float(torch.linalg.vector_norm(a64) * torch.linalg.vector_norm(b64))
    if denominator <= 1e-30:
        raise ValueError('zero update')
    cosine = float(torch.dot(a64, b64)) / denominator
    return math.acos(max(-1.0, min(1.0, cosine)))


def randomize_per_tensor(vector, params, seed):
    rng = torch.Generator(device='cpu').manual_seed(seed)
    chunks, offset = [], 0
    for param in params:
        n = param.numel()
        source = vector[offset:offset + n]
        perm = torch.randperm(n, generator=rng)
        signs = torch.randint(0, 2, (n,), generator=rng, dtype=torch.int8).float().mul_(2).sub_(1)
        chunks.append(source[perm] * signs)
        offset += n
    if offset != vector.numel():
        raise ValueError('parameter vector alignment mismatch')
    return torch.cat(chunks)


def make_stepper(params, initial, saved, cfg):
    base_lr = float(saved['optimizer_state_dict']['param_groups'][0]['lr'])

    def step(vector, lr_multiplier=1.0):
        with torch.no_grad():
            for p, original in zip(params, initial, strict=True):
                p.copy_(original)
        optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer_state_dict']))
        if any(abs(float(g['lr']) - base_lr) > 1e-15 for g in optimizer.param_groups):
            raise ValueError('unexpected differing learning rates')
        for group in optimizer.param_groups:
            group['lr'] = base_lr * lr_multiplier
        prior.assign_vector(params, vector)
        preclip = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
        optimizer.step()
        delta = torch.cat([(p.detach() - original).float().reshape(-1)
                           for p, original in zip(params, initial, strict=True)])
        del optimizer
        return delta, preclip

    return step, base_lr


def calibrate(step, ordinary, direction, baseline_delta, target_delta):
    """Select alpha using only update geometry; never inspect dev outcomes."""
    target_angle = angle(target_delta, baseline_delta)
    target_norm = float(torch.linalg.vector_norm(target_delta.double()))
    trials = {}

    def inspect(alpha):
        if alpha in trials:
            return
        candidate = ordinary + alpha * direction
        delta, _ = step(candidate)
        trials[alpha] = {'alpha': alpha, 'angle': angle(delta, baseline_delta),
                         'norm': float(torch.linalg.vector_norm(delta.double()))}
        del delta, candidate

    for a in ALPHAS:
        inspect(a)
    for _ in range(5):
        ordered = sorted(trials)
        best = min(ordered, key=lambda x: (abs(trials[x]['angle'] - target_angle), x))
        index = ordered.index(best)
        if index > 0:
            inspect((ordered[index - 1] + best) / 2.0)
        if index + 1 < len(ordered):
            inspect((best + ordered[index + 1]) / 2.0)
    alpha = min(trials, key=lambda x: (abs(trials[x]['angle'] - target_angle), x))
    vector = ordinary + alpha * direction
    lr_scale = 1.0
    # Re-evaluate after rescaling; limited floating point effects are recorded.
    for _ in range(3):
        delta, _ = step(vector, lr_scale)
        actual = float(torch.linalg.vector_norm(delta.double()))
        del delta
        if actual <= 1e-30:
            raise ValueError('zero control update')
        lr_scale *= target_norm / actual
    delta, preclip = step(vector, lr_scale)
    actual_norm = float(torch.linalg.vector_norm(delta.double()))
    actual_angle = angle(delta, baseline_delta)
    angle_error = abs(actual_angle - target_angle)
    angle_tolerance = max(0.002, 0.1 * target_angle)
    norm_relative_error = abs(actual_norm / target_norm - 1.0)
    geometry = {
        'alpha': alpha, 'lr_multiplier': lr_scale, 'target_norm': target_norm,
        'actual_norm': actual_norm, 'norm_relative_error': norm_relative_error,
        'target_angle_radians': target_angle, 'actual_angle_radians': actual_angle,
        'angle_absolute_error_radians': angle_error, 'angle_tolerance_radians': angle_tolerance,
        'match_pass': norm_relative_error <= 0.02 and angle_error <= angle_tolerance,
        'preclip_gradient_l2': preclip, 'trials': [trials[a] for a in sorted(trials)],
    }
    return vector, delta, geometry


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
    ann_path = prior.ANNOTATIONS / 'annotations.jsonl'
    ann_summary = json.loads((prior.ANNOTATIONS / 'summary.json').read_text(encoding='utf8'))
    if (prior.sha(train_path) != manifest['sample_sha256']
            or ann_summary['source_sha256'] != prior.sha(train_path)
            or ann_summary['annotation_sha256'] != prior.sha(ann_path)
            or ann_summary['config_sha256'] != prior.sha(prior.CONFIG)):
        raise ValueError('provenance mismatch')
    dev = []
    for op in OPS:
        path = data / f'{op}_candidate_validation.jsonl'
        if prior.sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('development checksum mismatch')
        dev.extend(prior.read_jsonl(path))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    for filename, expected in ann_summary['tokenizer_file_sha256'].items():
        if prior.sha(ROOT / cfg['model'] / filename) != expected:
            raise ValueError('tokenizer mismatch: ' + filename)
    chosen = old.select(prior.read_jsonl(train_path), prior.read_jsonl(ann_path), dev, tokenizer, cfg)
    probes = fresh_probes(dev, chosen, tokenizer, cfg)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    report = {'status': 'running', 'training_seed': SEED, 'probe_seed': PROBE_SEED,
        'control_seed': CONTROL_SEED, 'data_sha256': prior.sha(train_path),
        'annotation_sha256': prior.sha(ann_path), 'config_sha256': prior.sha(prior.CONFIG),
        'script_sha256': prior.sha(Path(__file__)), 'source_projection_script_sha256': prior.sha(Path(old.__file__)),
        'samples': {role: [{'sample_id': r['sample_id'], 'operation': r['operation'], 'task_kind': r['task_kind'],
            'language': r['language'], 'group_keys': r['group_keys']} for r, _ in records]
            for role, records in {**chosen, 'fresh_probe': probes}.items()},
        'states': {}, 'limitations': [
            'One seed, three historical checkpoints, four local one-step batches per checkpoint; no complete training.',
            'Fresh candidate-dev probes share one selection across states and batches; prior project-wide usage cannot be excluded.',
            'Matching uses outcomes of optimizer geometry only; control gradient and LR multipliers differ from the matched branch.',
            'Aggregate update norm and angle do not imply matching per-layer or per-coordinate structure.',
            'Unmatched control pairs must not be described as matched; all local observations are retained.',
            'Fixed-reference NLL is not task accuracy or generated-answer quality.',
            'Automatic reference spans and source labels have not been independently human reviewed.',
            'A post-optimizer calibration is a local analysis, not a practical validated full-training method.',
        ]}
    identity = {op: op for op in OPS}
    wrong = {op: OPS[(i + 1) % len(OPS)] for i, op in enumerate(OPS)}

    for checkpoint_step in STEPS:
        cp = prior.SCM / 'adapters' / f'token_clip_seed{SEED}' / 'checkpoints' / f'step_{checkpoint_step:04d}'
        metadata = json.loads((cp / 'metadata.json').read_text(encoding='utf8'))
        saved = torch.load(cp / 'optimizer_rng.pt', map_location='cpu', weights_only=True)
        if metadata['step'] != checkpoint_step or saved['step'] != checkpoint_step or saved['seed'] != SEED:
            raise ValueError('checkpoint metadata mismatch')
        base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, cp / 'adapter', is_trainable=True).eval()
        params = [p for name, p in model.named_parameters() if p.requires_grad]
        if not params:
            raise ValueError('no trainable parameters')
        original = [p.detach().clone() for p in params]
        step, base_lr = make_stepper(params, original, saved, cfg)
        baseline_probe = prior.evaluate(model, probes, tokenizer, cfg)
        ref_groups = {op: [] for op in OPS}
        for row, ann in chosen['reference']:
            gradient, _ = prior.get_gradients(model, params, row, ann, tokenizer, cfg, need_full=False)
            ref_groups[row['operation']].append(old.unit(gradient))
        refs = {op: old.unit(torch.stack(ref_groups[op]).mean(dim=0)) for op in OPS}
        state = {'checkpoint_adapter_sha256': prior.sha(cp / 'adapter/adapter_model.safetensors'),
                 'checkpoint_optimizer_sha256': prior.sha(cp / 'optimizer_rng.pt'),
                 'base_learning_rate': base_lr, 'baseline_probe': baseline_probe, 'batches': {}}
        for batch_i in range(4):
            grouped = {op: [] for op in OPS}
            for row, _ in chosen[f'update{batch_i}']:
                grouped[row['operation']].append(old.full_gradient(model, params, row, tokenizer, cfg))
            groups = {op: torch.stack(grouped[op]).mean(dim=0) for op in OPS}
            ordinary = torch.stack([groups[op] for op in OPS]).mean(dim=0)
            projected = old.scale_norm(old.project_groups(groups, refs, identity), ordinary)
            mismatched = old.scale_norm(old.project_groups(groups, refs, wrong), ordinary)
            perturbation = projected - ordinary
            perturb_norm = float(torch.linalg.vector_norm(perturbation))
            if perturb_norm <= 1e-20:
                raise ValueError('zero projection perturbation')
            wrong_direction = old.unit(mismatched - ordinary) * perturb_norm
            random_direction = old.unit(randomize_per_tensor(perturbation, params,
                CONTROL_SEED + 10 * checkpoint_step + batch_i)) * perturb_norm
            ordinary_delta, ordinary_preclip = step(ordinary)
            ordinary_probe = prior.evaluate(model, probes, tokenizer, cfg)
            matched_delta, matched_preclip = step(projected)
            projected_probe = prior.evaluate(model, probes, tokenizer, cfg)
            batch = {'ordinary_sft': {'preclip_gradient_l2': ordinary_preclip,
                         'actual_update_l2': float(torch.linalg.vector_norm(ordinary_delta.double())),
                         'probe': ordinary_probe},
                     'matched_projection': {'preclip_gradient_l2': matched_preclip,
                         'actual_update_l2': float(torch.linalg.vector_norm(matched_delta.double())),
                         'angle_to_ordinary_radians': angle(matched_delta, ordinary_delta),
                         'gradient_cosine_to_ordinary': diag.cosine(ordinary, projected),
                         'probe': projected_probe}, 'controls': {}}
            for name, direction in (('wrong_reference', wrong_direction), ('random_tensorwise', random_direction)):
                vector, delta, geometry = calibrate(step, ordinary, direction, ordinary_delta, matched_delta)
                geometry['gradient_cosine_to_ordinary'] = diag.cosine(ordinary, vector)
                geometry['probe'] = prior.evaluate(model, probes, tokenizer, cfg)
                batch['controls'][name] = geometry
                del vector, delta
            with torch.no_grad():
                for p, p0 in zip(params, original, strict=True):
                    p.copy_(p0)
            state['batches'][str(batch_i)] = batch
            print('UPDATE_MATCH_BATCH_COMPLETE', checkpoint_step, batch_i,
                  'passes', {k: v['match_pass'] for k, v in batch['controls'].items()},
                  'seconds', round(time.perf_counter()-started, 1), flush=True)
        report['states'][f'step{checkpoint_step:04d}'] = state
        del refs, ref_groups, params, model, base, original, step
        gc.collect()
        torch.cuda.empty_cache()
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter()-started,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('UPDATE_MATCH_COMPLETE', dest, prior.sha(dest / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
