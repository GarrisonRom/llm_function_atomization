#!/usr/bin/env python3
"""Observe exact MLP-channel gate derivatives and sketched LoRA gradients.

One output shard contains the four task views for the same material. No model
parameter or optimizer is updated; final-test records are not read.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(*values):
    return hashlib.sha256('|'.join(values).encode('utf8')).hexdigest()


def write_json(path, payload):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temp, path)


def save_npz(path, **arrays):
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def load_data(cfg):
    data = ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if manifest['status'] != cfg['data_manifest_status']:
        raise ValueError('unexpected corrected-data status')
    ops = cfg['operations']
    groups = defaultdict(dict)
    for name in [f'train_{op}.jsonl.gz' for op in ops] + ['development_both_views.jsonl.gz']:
        path = data / name
        if sha(path) != manifest['files'][name]['sha256']:
            raise ValueError('source file hash mismatch: ' + name)
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if name.startswith('development') and 'original_sample_id' in row:
                    continue
                split, op = row['split'], row['operation']
                if split not in ('candidate_train', 'candidate_validation') or op not in ops:
                    raise ValueError('unexpected split or operation')
                key = (split, row['pair_id'])
                if op in groups[key]:
                    raise ValueError('duplicate operation for a material: ' + repr(key))
                groups[key][op] = row
    ordered, materials, sources, counts = [], defaultdict(set), defaultdict(set), Counter()
    for (split, pair_id), views in groups.items():
        if set(views) != set(ops):
            raise ValueError('incomplete matched operation group: ' + pair_id)
        rows = [views[op] for op in ops]
        first = rows[0]
        for row in rows:
            if any(row[k] != first[k] for k in ('pair_id', 'split', 'task_family', 'source_dataset',
                                                  'language', 'material_sha256', 'group_keys')):
                raise ValueError('paired source metadata disagree: ' + pair_id)
            enc = row['tokenized']
            if (enc['prompt_length'] <= 0 or len(enc['input_ids']) - enc['prompt_length']
                    != len(enc['target_roles']) or not enc['target_roles']):
                raise ValueError('invalid target role alignment: ' + row['sample_id'])
        family = first['task_family']
        if family not in cfg['families']:
            raise ValueError('unexpected task family')
        counts[(split, family)] += 1
        materials[split].add(first['material_sha256'])
        sources[split].update(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in first['group_keys'])
        key = rank(cfg['ordering_seed'], split, family, pair_id)
        ordered.append((key, split, family, pair_id, rows))
    for split, expected in (('candidate_train', cfg['train_groups_per_family']),
                            ('candidate_validation', cfg['development_groups_per_family'])):
        for family in cfg['families']:
            if counts[(split, family)] != expected:
                raise ValueError(f'unexpected group count: {split}/{family}={counts[(split, family)]}')
    if materials['candidate_train'] & materials['candidate_validation']:
        raise ValueError('known material overlap between train and validation')
    if sources['candidate_train'] & sources['candidate_validation']:
        raise ValueError('known source-group overlap between train and validation')
    ordered.sort(key=lambda value: value[0])
    anchor_groups = set()
    for split in ('candidate_train', 'candidate_validation'):
        for family in cfg['families']:
            pool = [item for item in ordered if item[1:3] == (split, family)]
            anchor_groups.update((split, item[3]) for item in pool[:cfg['anchor_groups_per_family_split']])
    return ordered, anchor_groups, manifest


def init_projection(named, cfg, layers):
    coordinates, groups, layer_index = [], [], []
    for name, param in named:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.', name)
        if not match or ('.lora_A.' not in name and '.lora_B.' not in name):
            raise ValueError('unexpected trainable adapter parameter: ' + name)
        layer, part = int(match.group(1)), match.group(2)
        if not 0 <= layer < layers:
            raise ValueError('unexpected layer index')
        coordinates.append({'name': name, 'shape': list(param.shape), 'elements': param.numel(),
                            'layer': layer, 'module': part})
        groups.append(torch.full((param.numel(),), layer * 2 + (part == 'v_proj'),
                                 dtype=torch.long, device='cuda'))
        layer_index.append(torch.full((param.numel(),), layer, dtype=torch.long, device='cuda'))
    size = sum(p.numel() for _, p in named)
    generator = torch.Generator(device='cpu').manual_seed(cfg['sketch_seed'])
    global_bucket = torch.randint(cfg['global_sketch_dimensions'], (size,), generator=generator, dtype=torch.long).cuda()
    local_bucket = torch.randint(cfg['layer_sketch_dimensions'], (size,), generator=generator, dtype=torch.long).cuda()
    signs = (torch.randint(2, (size,), generator=generator, dtype=torch.int8).float().mul_(2).sub_(1)).cuda()
    layer_bucket = torch.cat(layer_index).mul_(cfg['layer_sketch_dimensions']).add_(local_bucket)
    return coordinates, torch.cat(groups), global_bucket, layer_bucket, signs


def pack(grads, gate_count, params, projection, cfg, layers, channels, anchor):
    gate_grads = grads[:gate_count]
    if any(g is None for g in gate_grads):
        raise ValueError('a channel gate has no gradient')
    gate = torch.stack([g.detach().float() for g in gate_grads])
    if gate.shape != (layers, channels) or not bool(torch.isfinite(gate).all()):
        raise ValueError('invalid channel gradient')
    flat = torch.cat([torch.zeros(p.numel(), device='cuda', dtype=torch.float32) if g is None
                      else g.detach().float().reshape(-1)
                      for g, p in zip(grads[gate_count:], params, strict=True)])
    if not bool(torch.isfinite(flat).all()):
        raise ValueError('non-finite LoRA gradient')
    group_idx, global_bucket, layer_bucket, signs = projection
    norm_sq = torch.zeros(layers * 2, device='cuda', dtype=torch.float32)
    norm_sq.scatter_add_(0, group_idx, flat.square())
    global_sketch = torch.zeros(cfg['global_sketch_dimensions'], device='cuda', dtype=torch.float32)
    global_sketch.scatter_add_(0, global_bucket, flat * signs)
    layer_sketch = torch.zeros(layers * cfg['layer_sketch_dimensions'], device='cuda', dtype=torch.float32)
    layer_sketch.scatter_add_(0, layer_bucket, flat * signs)
    return {'gate': gate.cpu().numpy(),
            'global_sketch': global_sketch.cpu().numpy(),
            'layer_sketch': layer_sketch.reshape(layers, -1).cpu().numpy(),
            'qv_norm_sq': norm_sq.reshape(layers, 2).cpu().numpy(),
            'exact_lora': flat.cpu().numpy() if anchor else None}


def observe_one(model, gates, params, row, projection, cfg, layers, channels, anchor):
    encoded = row['tokenized']
    ids, prompt_n = encoded['input_ids'], encoded['prompt_length']
    labels = torch.tensor(ids[prompt_n:], dtype=torch.long, device='cuda')
    inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
    role = cfg['role_by_operation'][row['operation']]
    indices = [i for i, name in enumerate(encoded['target_roles']) if name == role]
    outputs = model(input_ids=inputs, use_cache=False)
    logits = outputs.logits[0, prompt_n - 1:prompt_n - 1 + len(labels), :].float()
    losses = F.cross_entropy(logits, labels, reduction='none')
    full_loss = losses.mean()
    if not bool(torch.isfinite(full_loss)):
        raise ValueError('non-finite whole-answer loss: ' + row['sample_id'])
    targets = tuple(gates) + tuple(params)
    full_grads = torch.autograd.grad(full_loss, targets, retain_graph=bool(indices), allow_unused=True)
    full = pack(full_grads, len(gates), params, projection, cfg, layers, channels, anchor)
    del full_grads
    role_pack = None
    if indices:
        role_loss = losses[indices].sum() / len(labels)
        role_grads = torch.autograd.grad(role_loss, targets, allow_unused=True)
        role_pack = pack(role_grads, len(gates), params, projection, cfg, layers, channels, anchor)
        del role_grads, role_loss
    meta = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation', 'task_family',
                                    'task_variant', 'instruction_variant', 'language', 'instruction_language',
                                    'source_dataset', 'group_keys', 'material_sha256')}
    meta.update({'prompt_tokens': prompt_n, 'target_tokens_including_eos': len(labels),
                 'target_role': role, 'strict_role_tokens': len(indices),
                 'target_role_counts': dict(Counter(encoded['target_roles'])),
                 'loss': float(full_loss.detach()), 'role_available': bool(indices)})
    del outputs, logits, losses, full_loss, labels, inputs
    return meta, full, role_pack


def run_checkpoint(cfg, checkpoint, ordered, anchor_groups, out, provenance):
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError(f'insufficient free GPU memory at checkpoint start: {free / 1024**3:.2f} GiB')
    name = checkpoint['name']
    adapter = ROOT / checkpoint['adapter']
    dest, anchors_dir = out / 'shards' / name, out / 'anchors' / name
    dest.mkdir(parents=True, exist_ok=True)
    anchors_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in dest.glob('*.npz')}
    if len(existing) == len(ordered):
        print('CHECKPOINT_ALREADY_COMPLETE', name, len(existing), flush=True)
        return
    model_dir = ROOT / cfg['model']
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True).eval()
    model.config.use_cache = False
    decoder_layers = model.get_base_model().model.layers
    layers, channels = len(decoder_layers), int(model.config.intermediate_size)
    if (layers, channels) != (28, 6144):
        raise ValueError(f'unexpected model shape {layers} x {channels}')
    gates = [torch.ones(channels, dtype=torch.float32, device='cuda', requires_grad=True) for _ in decoder_layers]
    hooks = []
    for layer, gate in zip(decoder_layers, gates, strict=True):
        def apply_gate(module, args, selected_gate=gate):
            x = args[0]
            return (x * selected_gate.to(dtype=x.dtype), *args[1:])
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(apply_gate))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    coordinates, *projection = init_projection(named, cfg, layers)
    coordinates_path = out / f'parameter_coordinates_{name}.json'
    if coordinates_path.exists():
        if json.loads(coordinates_path.read_text(encoding='utf8')) != coordinates:
            raise ValueError('resume parameter coordinates changed')
    else:
        write_json(coordinates_path, coordinates)
    start = time.monotonic()
    try:
        for _, split, family, pair_id, rows in ordered:
            shard_name = rank(split, pair_id)
            path = dest / (shard_name + '.npz')
            anchor_path = anchors_dir / (shard_name + '.npz')
            if path.exists():
                if (split, pair_id) in anchor_groups and not anchor_path.exists():
                    raise ValueError('completed anchor shard lacks exact vectors')
                continue
            is_anchor = (split, pair_id) in anchor_groups
            meta, whole, span = [], [], []
            for row in rows:
                a, b, c = observe_one(model, gates, params, row, projection, cfg, layers, channels, is_anchor)
                meta.append(a); whole.append(b); span.append(c)
            fields = {}
            for mode, values in (('whole', whole), ('span', span)):
                for key, shape in (('gate', (layers, channels)),
                                   ('global_sketch', (cfg['global_sketch_dimensions'],)),
                                   ('layer_sketch', (layers, cfg['layer_sketch_dimensions'])),
                                   ('qv_norm_sq', (layers, 2))):
                    fields[mode + '_' + key] = np.stack([value[key] if value is not None
                                                         else np.full(shape, np.nan, dtype=np.float32)
                                                         for value in values]).astype(np.float32, copy=False)
            fields['metadata'] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf8'), dtype=np.uint8)
            if is_anchor:
                size = sum(p.numel() for p in params)
                save_npz(anchor_path,
                    metadata=fields['metadata'],
                    whole_lora=np.stack([x['exact_lora'] for x in whole]),
                    span_lora=np.stack([x['exact_lora'] if x is not None else np.full(size, np.nan, dtype=np.float32)
                                        for x in span]))
            save_npz(path, **fields)
            existing.add(shard_name)
            if len(existing) % cfg['progress_groups'] == 0 or len(existing) == len(ordered):
                info = {'status': 'running', 'checkpoint': name, 'groups_completed': len(existing),
                        'groups_total': len(ordered), 'tasks_completed': len(existing) * len(cfg['operations']),
                        'elapsed_checkpoint_seconds': round(time.monotonic() - start, 2),
                        'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                        'gpu_peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 1024**3, 3),
                        'updated_utc': datetime.now(timezone.utc).isoformat()}
                write_json(out / 'status.json', info)
                print('NEURON_GRADIENT_PROGRESS', json.dumps(info, ensure_ascii=False), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        del model, base, gates, params, named, projection, hooks
        torch.cuda.empty_cache()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if cfg['gpu_max_memory_fraction'] > 0.45:
        raise ValueError('configured GPU memory fraction exceeds authorized limit')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    ordered, anchor_groups, manifest = load_data(cfg)
    out = ROOT / cfg['output_directory']
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance = {'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                  'data_manifest_sha256': sha(ROOT / cfg['data_directory'] / 'manifest.json'),
                  'model_config_sha256': sha(ROOT / cfg['model'] / 'config.json'),
                  'adapters': {item['name']: sha(ROOT / item['adapter'] / 'adapter_model.safetensors')
                               for item in cfg['checkpoints']},
                  'groups': len(ordered), 'samples_per_checkpoint': len(ordered) * len(cfg['operations']),
                  'anchor_groups_per_checkpoint': len(anchor_groups), 'limitations': cfg['limitations']}
    prov_path = out / 'provenance.json'
    if prov_path.exists():
        if json.loads(prov_path.read_text(encoding='utf8')) != provenance:
            raise ValueError('resume provenance mismatch')
    else:
        if shutil.disk_usage(out).free < 50 * 1024**3:
            raise RuntimeError('less than 50 GiB disk free')
        write_json(prov_path, provenance)
    started = time.monotonic()
    try:
        for checkpoint in cfg['checkpoints']:
            run_checkpoint(cfg, checkpoint, ordered, anchor_groups, out, provenance)
        result = {'status': 'complete_unreviewed_neuron_channel_observation',
                  'groups_per_checkpoint': len(ordered),
                  'samples_per_checkpoint': len(ordered) * len(cfg['operations']),
                  'checkpoints': [item['name'] for item in cfg['checkpoints']],
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'provenance_sha256': sha(prov_path), 'limitations': cfg['limitations'],
                  'updated_utc': datetime.now(timezone.utc).isoformat()}
        write_json(out / 'result.json', result)
        write_json(out / 'status.json', result)
        print('NEURON_GRADIENT_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                   'message': str(exc), 'traceback': traceback.format_exc(),
                   'updated_utc': datetime.now(timezone.utc).isoformat()}
        write_json(out / 'failure.json', failure)
        write_json(out / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
