#!/usr/bin/env python3
"""Extract exact shared-checkpoint span directions and forward-only controls."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import math
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def load_rows(cfg, plan, op, partition):
    data = ROOT / cfg['data_directory']
    name = f'train_{op}.jsonl.gz' if partition == 'discovery' else 'development_both_views.jsonl.gz'
    path = data / name
    if sha(path) != plan['source_sha256'][name]:
        raise ValueError('source changed: ' + name)
    wanted = {p for pairs in plan['pairs'][partition].values() for p in pairs}
    found = {}
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['operation'] != op or row['pair_id'] not in wanted:
                continue
            if partition != 'discovery' and 'original_sample_id' in row:
                continue
            if row['pair_id'] in found:
                raise ValueError('duplicate sample for selected pair')
            found[row['pair_id']] = row
    if set(found) != wanted:
        raise ValueError('selected pair IDs not found')
    return [found[p] for family in cfg['families'] for p in plan['pairs'][partition][family]]


def make_model(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError(f'insufficient free GPU memory: {free / 1024**3:.2f} GiB')
    if cfg['gpu_max_memory_fraction'] > .4:
        raise ValueError('GPU fraction exceeds the experiment limit')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, ROOT / cfg['initial_adapter'], is_trainable=True).eval()
    model.config.use_cache = False
    named = [(name, p) for name, p in model.named_parameters() if '.lora_B.' in name and p.requires_grad]
    for name, p in model.named_parameters():
        if p.requires_grad and '.lora_B.' not in name:
            p.requires_grad_(False)
    if not named or any(torch.count_nonzero(p.detach()).item() != 0 for _, p in named):
        raise ValueError('initial LoRA B factors are not exactly zero')
    coords, offset = [], 0
    for name, p in named:
        coords.append({'name': name, 'shape': list(p.shape), 'start': offset, 'end': offset + p.numel()})
        offset += p.numel()
    return model, named, coords, offset


def losses(model, row, roles):
    enc = row['tokenized']
    ids, prompt_n, labels = enc['input_ids'], enc['prompt_length'], enc['target_roles']
    if len(labels) != len(ids) - prompt_n:
        raise ValueError('bad token role alignment')
    needed = sorted({i for role in roles for i, name in enumerate(labels)
                     if role == 'whole' or name == role})
    if not needed:
        raise ValueError('no selected target tokens')
    inputs = torch.tensor([ids], device='cuda', dtype=torch.long)
    output = model(input_ids=inputs, use_cache=False)
    positions = torch.tensor([prompt_n - 1 + i for i in needed], device='cuda', dtype=torch.long)
    target = torch.tensor([ids[prompt_n + i] for i in needed], device='cuda', dtype=torch.long)
    logits = output.logits[0].index_select(0, positions).float()
    all_losses = F.cross_entropy(logits, target, reduction='none')
    mapping = {idx: pos for pos, idx in enumerate(needed)}
    result = {}
    for role in roles:
        indices = [mapping[i] for i, label in enumerate(labels) if role == 'whole' or label == role]
        if indices:
            result[role] = all_losses[indices].mean()
    return result


def flatten(grads):
    if any(g is None for g in grads):
        raise ValueError('a parameter has no gradient')
    vector = torch.cat([g.detach().float().reshape(-1) for g in grads])
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('non-finite gradient')
    return vector


def apply(named, coords, delta):
    with torch.no_grad():
        for (_, p), c in zip(named, coords, strict=True):
            p.copy_(delta[c['start']:c['end']].reshape(p.shape).to(p.dtype))


def mean_loss(model, rows, role):
    values = []
    with torch.inference_mode():
        for row in rows:
            values.append(float(losses(model, row, [role])[role].item()))
    if not all(math.isfinite(x) for x in values):
        raise ValueError('non-finite forward loss')
    return float(np.mean(values))


def unit(vector):
    norm = float(torch.linalg.vector_norm(vector))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('zero or invalid direction')
    return vector / norm, norm


def direction_statistics(vector, coords):
    groups = []
    for c in coords:
        part = vector[c['start']:c['end']].reshape(c['shape'])
        row_norm = torch.linalg.vector_norm(part, dim=1)
        largest = torch.topk(row_norm, min(3, len(row_norm)))
        groups.append({'parameter': c['name'], 'l2': float(torch.linalg.vector_norm(part)),
                       'top_output_rows': [{'index': int(i), 'l2': float(v)}
                                           for i, v in zip(largest.indices, largest.values, strict=True)]})
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op = args.operation
    if op not in cfg['operations']:
        raise ValueError('unknown operation')
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    if plan.get('status') != 'complete' or plan['config_sha256'] != sha(CONFIG):
        raise ValueError('plan or config changed')
    adapter = ROOT / cfg['initial_adapter'] / 'adapter_model.safetensors'
    if sha(adapter) != plan['initial_adapter_sha256']:
        raise ValueError('initial adapter changed')
    discovery, tuning = load_rows(cfg, plan, op, 'discovery'), load_rows(cfg, plan, op, 'tuning')
    dest = run / 'discovery' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    start = time.monotonic()
    try:
        model, named, coords, size = make_model(cfg)
        params = [p for _, p in named]
        torch.cuda.reset_peak_memory_stats()
        write_json(dest / 'coordinates.json', coords)
        roles = ['whole', cfg['primary_role'][op]] + cfg['extra_roles'][op]
        roles = list(dict.fromkeys(roles))
        sums = {role: torch.zeros(size, device='cuda', dtype=torch.float32) for role in roles}
        counts = Counter()
        ids = []
        primary = cfg['primary_role'][op]
        whole_mat = np.lib.format.open_memmap(dest / 'sample_gradient_whole.npy', mode='w+', dtype=np.float32, shape=(len(discovery), size))
        span_mat = np.lib.format.open_memmap(dest / 'sample_gradient_primary.npy', mode='w+', dtype=np.float32, shape=(len(discovery), size))
        per_sample = []
        backward_calls = 0
        for index, row in enumerate(discovery):
            available = [role for role in roles if role == 'whole' or role in row['tokenized']['target_roles']]
            values = losses(model, row, available)
            if primary not in values or 'whole' not in values:
                raise ValueError('selected discovery sample lacks primary role')
            record = {'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'task_family': row['task_family'],
                      'role_tokens': dict(Counter(row['tokenized']['target_roles'])), 'loss': {}}
            for j, role in enumerate(available):
                grad = torch.autograd.grad(values[role], params, retain_graph=j < len(available) - 1, allow_unused=False)
                g = flatten(grad)
                sums[role] += g
                counts[role] += 1
                backward_calls += 1
                if role == 'whole':
                    whole_mat[index] = g.cpu().numpy()
                if role == primary:
                    span_mat[index] = g.cpu().numpy()
                record['loss'][role] = float(values[role].detach())
                del grad, g
            ids.append(row['sample_id'])
            per_sample.append(record)
            if (index + 1) % 10 == 0:
                print('GRADIENT_PROGRESS', op, index + 1, '/', len(discovery), flush=True)
            del values
        whole_mat.flush(); span_mat.flush()
        del whole_mat, span_mat
        directions = {}
        norms = {}
        for role in roles:
            if counts[role]:
                v, n = unit(-sums[role] / counts[role])
                directions[role] = v
                norms[role] = n
        if 'whole' not in directions or primary not in directions:
            raise ValueError('missing required direction')
        generator = torch.Generator(device='cuda').manual_seed(cfg['seed'] + cfg['operations'].index(op))
        random_direction, _ = unit(torch.randn(size, device='cuda', generator=generator))
        directions['random'] = random_direction
        finite_estimate = torch.zeros(size, dtype=torch.float32, device='cuda')
        epsilon = float(cfg['finite_difference_epsilon_l2'])
        probes = []
        for index in range(cfg['random_projection_count']):
            z, _ = unit(torch.randn(size, device='cuda', generator=generator))
            apply(named, coords, epsilon * z)
            plus = mean_loss(model, discovery, primary)
            apply(named, coords, -epsilon * z)
            minus = mean_loss(model, discovery, primary)
            deriv = (plus - minus) / (2 * epsilon)
            finite_estimate += deriv * z
            probes.append({'index': index, 'plus': plus, 'minus': minus, 'directional_derivative': deriv})
            print('FORWARD_DIRECTION_PROGRESS', op, index + 1, '/', cfg['random_projection_count'], flush=True)
        directions['forward_only'], norms['forward_estimate'] = unit(-finite_estimate / len(probes))
        zero = torch.zeros(size, device='cuda')
        apply(named, coords, zero)
        radii = []
        for radius in cfg['radius_grid_l2']:
            apply(named, coords, float(radius) * directions['whole'])
            radii.append({'radius': radius, 'mean_full_answer_nll': mean_loss(model, tuning, 'whole')})
            print('RADIUS_PROGRESS', op, radius, radii[-1]['mean_full_answer_nll'], flush=True)
        chosen = min((x for x in radii if x['radius'] > 0), key=lambda x: x['mean_full_answer_nll'])
        apply(named, coords, zero)
        if any(torch.count_nonzero(p).item() for p in params):
            raise ValueError('failed to restore initial parameters')
        save = {name: value.detach().cpu().numpy().astype(np.float32) for name, value in directions.items()}
        with (dest / 'directions.npz').open('xb') as stream:
            np.savez_compressed(stream, **save)
        write_json(dest / 'per_sample.json', per_sample)
        write_json(dest / 'direction_localization.json', {name: direction_statistics(value, coords)
                                                           for name, value in directions.items() if name != 'random'})
        report = {'status': 'complete', 'operation': op, 'primary_role': primary, 'role_counts': dict(counts),
                  'samples': len(discovery), 'tuning_samples': len(tuning), 'parameter_count': size,
                  'role_mean_gradient_l2': norms, 'radius_search': radii, 'selected_radius_l2': chosen['radius'],
                  'forward_only_probes': probes, 'forward_only_direction_count': len(probes),
                  'gradient_forward_passes': len(discovery), 'backward_calls': backward_calls,
                  'forward_only_forward_passes': len(discovery) * len(probes) * 2,
                  'radius_tuning_forward_passes': len(tuning) * len(radii),
                  'elapsed_seconds': round(time.monotonic() - start, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'config_sha256': sha(CONFIG), 'plan_sha256': sha(run / 'plan.json'),
                  'coordinates_sha256': sha(dest / 'coordinates.json'), 'directions_sha256': sha(dest / 'directions.npz'),
                  'sample_whole_sha256': sha(dest / 'sample_gradient_whole.npy'),
                  'sample_primary_sha256': sha(dest / 'sample_gradient_primary.npy'),
                  'limitations': ['All directions are restricted to initial LoRA B coordinates.',
                                  'Only eight random directions are used for the forward-only estimate.',
                                  'A strictly annotated output token span is not a standalone causal mechanism.',
                                  'Tune minimizes teacher-forced answer NLL, not free-generation task accuracy.']}
        write_json(dest / 'result.json', report)
        print('DISCOVERY_COMPLETE', op, json.dumps({'role_counts': dict(counts), 'selected_radius': chosen['radius'],
                                                    'seconds': report['elapsed_seconds']}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                           'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
