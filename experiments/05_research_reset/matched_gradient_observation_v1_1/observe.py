#!/usr/bin/env python3
"""Record fixed-checkpoint matched full/role gradients in resumable group shards.

This is descriptive teacher-forced measurement. No optimizer step is performed.
"""
from __future__ import annotations

import collections
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
for dep in (ROOT / '.deps/pyarrow',):
    if dep.exists():
        sys.path.insert(0, str(dep))
import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
SPLITS = ('candidate_train', 'candidate_validation')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path, obj):
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(temporary, path)


def gpu_others():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                            capture_output=True, text=True, check=True, timeout=10)
    return [int(value.strip()) for value in result.stdout.splitlines()
            if value.strip().isdigit() and int(value.strip()) != os.getpid()]


def unpack_groups(path):
    group = []
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if group and row['pair_id'] != group[0]['pair_id']:
                if len(group) != 4 or tuple(x['operation'] for x in group) != OPS:
                    raise ValueError('incomplete or unordered group')
                yield group
                group = []
            group.append(row)
    if group:
        if len(group) != 4 or tuple(x['operation'] for x in group) != OPS:
            raise ValueError('incomplete final group')
        yield group


def flat_gradients(grads, params):
    pieces = [torch.zeros_like(p, dtype=torch.float32).reshape(-1) if grad is None else grad.detach().float().reshape(-1)
              for grad, p in zip(grads, params, strict=True)]
    vector = torch.cat(pieces)
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('non-finite parameter gradient')
    return vector


def sketch(vector, buckets, signs, dimension):
    out = torch.zeros(dimension, dtype=torch.float32, device='cuda')
    out.scatter_add_(0, buckets, vector * signs)
    return out


def observe_one(model, params, row, buckets, signs, dim, save_anchor, save_role_anchor):
    encoded = row['tokenized']
    prompt_n = encoded['prompt_length']
    input_ids = encoded['input_ids']
    target_roles, input_roles = encoded['target_roles'], encoded['input_roles']
    labels = torch.tensor(input_ids[prompt_n:], dtype=torch.long, device='cuda')
    inputs = torch.tensor([input_ids], dtype=torch.long, device='cuda')
    if len(input_roles) != prompt_n or len(target_roles) != len(labels) or not len(labels):
        raise ValueError('stored token/role length mismatch ' + row['sample_id'])
    embedded = model.get_input_embeddings()(inputs).detach().requires_grad_(True)
    result = model(inputs_embeds=embedded, use_cache=False)
    logits = result.logits[0, prompt_n - 1:prompt_n - 1 + len(labels), :].float()
    losses = F.cross_entropy(logits, labels, reduction='none')
    loss = losses.mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError('non-finite loss ' + row['sample_id'])
    all_grads = torch.autograd.grad(loss, (*params, embedded), retain_graph=True, allow_unused=True)
    full = flat_gradients(all_grads[:-1], params)
    embedding_grad = all_grads[-1]
    if embedding_grad is None or not bool(torch.isfinite(embedding_grad).all()):
        raise ValueError('missing or non-finite input sensitivity')
    input_norms = torch.linalg.vector_norm(embedding_grad[0, :prompt_n, :].float(), dim=-1).cpu().numpy()
    inputs_summary = {}
    for name in sorted(set(input_roles)):
        positions = [i for i, role in enumerate(input_roles) if role == name]
        values = input_norms[positions]
        inputs_summary[name] = {'tokens': len(positions), 'mean_token_l2': float(values.mean()),
                                'sum_token_l2': float(values.sum())}
    full_norm = float(torch.linalg.vector_norm(full))
    full_sketch = sketch(full, buckets, signs, dim)
    full_array = full_sketch.detach().cpu().numpy()
    role_arrays, role_records = [], []
    role_sum = torch.zeros_like(full)
    role_anchor = None
    roles = sorted(set(target_roles))
    anchor_role_name = next((r for r in roles if r not in ('output_format', 'boundary', 'unknown', 'eos')), None)
    for index, role in enumerate(roles):
        indices = [i for i, value in enumerate(target_roles) if value == role]
        contribution = losses[indices].sum() / len(labels)
        gradients = torch.autograd.grad(contribution, params, retain_graph=index + 1 < len(roles), allow_unused=True)
        vector = flat_gradients(gradients, params)
        role_sum.add_(vector)
        projection = sketch(vector, buckets, signs, dim)
        role_records.append({'role': role, 'tokens': len(indices), 'loss_contribution': float(contribution.detach()),
                             'gradient_l2': float(torch.linalg.vector_norm(vector)),
                             'sketch_l2': float(torch.linalg.vector_norm(projection))})
        role_arrays.append(projection.detach().cpu().numpy())
        if save_role_anchor and role == anchor_role_name:
            role_anchor = vector.detach().cpu().numpy()
        del gradients, vector, projection, contribution
    relative_error = float(torch.linalg.vector_norm(role_sum - full)) / max(full_norm, 1e-20)
    meta = {key: row[key] for key in ('sample_id', 'pair_id', 'parent_sample_id', 'split', 'operation',
                                    'task_family', 'task_variant', 'instruction_variant', 'language',
                                    'instruction_language', 'domain', 'source_dataset', 'group_keys', 'material_sha256')}
    meta.update({'prompt_tokens': prompt_n, 'target_tokens_with_eos': len(labels),
                 'loss': float(loss.detach()), 'gradient_l2': full_norm,
                 'sketch_l2': float(torch.linalg.vector_norm(full_sketch)),
                 'roles': role_records, 'input_region_sensitivity': inputs_summary,
                 'decomposition_relative_l2_error': relative_error,
                 'role_anchor': anchor_role_name if role_anchor is not None else None})
    exact_full = full.detach().cpu().numpy() if save_anchor else None
    del all_grads, embedded, embedding_grad, result, logits, losses, full, role_sum, full_sketch, labels, inputs
    return meta, full_array, role_arrays, exact_full, role_anchor


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    data = base / 'data'
    prepared = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if prepared['status'] != 'complete_candidate_labels_unreviewed' or prepared['config_sha256'] != digest(CONFIG):
        raise ValueError('prepared data/config mismatch')
    for split in SPLITS:
        if digest(data / prepared['files'][split]['path']) != prepared['files'][split]['sha256']:
            raise ValueError('prepared partition hash mismatch ' + split)
    adapter = ROOT / cfg['checkpoint_adapter']
    if digest(adapter / 'adapter_model.safetensors') != prepared['checkpoint_adapter_sha256']:
        raise ValueError('checkpoint mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    other_pids = gpu_others()
    sharing = os.environ.get('MATCHED_GRADIENT_ALLOW_GPU_SHARING') == '1'
    if other_pids and not sharing:
        raise RuntimeError('GPU occupied by other processes; refusing contention')
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    torch.manual_seed(cfg['sketch_seed'])
    torch.cuda.manual_seed_all(cfg['sketch_seed'])
    out = base / 'gradients'
    partial = out.with_name(out.name + '.partial')
    if out.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True, exist_ok=True)
    lock = (partial / 'run.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance = {'config_sha256': digest(CONFIG), 'script_sha256': digest(Path(__file__)),
                  'prepared_manifest_sha256': digest(data / 'manifest.json'),
                  'adapter_sha256': prepared['checkpoint_adapter_sha256'],
                  'model_config_sha256': digest(ROOT / cfg['model'] / 'config.json'),
                  'sketch_seed': cfg['sketch_seed'], 'projection_dimensions': cfg['projection_dimensions']}
    prov_path = partial / 'provenance.json'
    if prov_path.exists():
        if json.loads(prov_path.read_text(encoding='utf8')) != provenance:
            raise ValueError('partial run provenance mismatch')
    else:
        write_json_atomic(prov_path, provenance)
    shard_dir = partial / 'groups'
    shard_dir.mkdir(exist_ok=True)
    print('GRADIENT_LOAD_MODEL', 'free_gib', round(free / 2**30, 2), 'sharing', sharing, flush=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True).eval()
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not named or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in named):
        raise ValueError('unexpected trainable parameter coordinates')
    names, params = zip(*named, strict=True)
    size = sum(param.numel() for param in params)
    coordinates = [{'name': name, 'shape': list(param.shape), 'dtype': str(param.dtype)} for name, param in named]
    coordinate_path = partial / 'coordinates.json'
    if coordinate_path.exists():
        if json.loads(coordinate_path.read_text(encoding='utf8')) != coordinates:
            raise ValueError('parameter coordinate mismatch on resume')
    else:
        write_json_atomic(coordinate_path, coordinates)
    generator = torch.Generator(device='cuda').manual_seed(cfg['sketch_seed'])
    dim = cfg['projection_dimensions']
    buckets = torch.randint(dim, (size,), generator=generator, dtype=torch.int64, device='cuda')
    signs = torch.randint(2, (size,), generator=generator, dtype=torch.int8, device='cuda').float().mul_(2).sub_(1)
    print('GRADIENT_READY', 'trainable_parameters', size, 'groups', prepared['groups'], flush=True)
    started = time.monotonic()
    counts = collections.Counter()
    completed, processed_now = 0, 0
    last_update = 0.0
    for split in SPLITS:
        for rows in unpack_groups(data / prepared['files'][split]['path']):
            family = rows[0]['task_family']
            if any(row['split'] != split or row['task_family'] != family or row['pair_id'] != rows[0]['pair_id']
                   for row in rows):
                raise ValueError('group provenance mismatch')
            anchor_index = counts[(split, family)]
            counts[(split, family)] += 1
            pair_id = rows[0]['pair_id']
            shard_name = hashlib.sha256(pair_id.encode('utf8')).hexdigest() + '.npz'
            shard = shard_dir / shard_name
            if shard.exists():
                completed += 1
                continue
            records, full_sketches, all_role_sketches, exact_full, exact_roles = [], [], [], [], []
            role_sample_indices, exact_full_indices, exact_role_indices = [], [], []
            for sample_index, row in enumerate(rows):
                meta, full_vec, role_vecs, full_anchor, role_anchor = observe_one(
                    model, params, row, buckets, signs, dim, anchor_index < 2, anchor_index == 0)
                records.append(meta)
                full_sketches.append(full_vec)
                all_role_sketches.extend(role_vecs)
                role_sample_indices.extend([sample_index] * len(role_vecs))
                if full_anchor is not None:
                    exact_full.append(full_anchor)
                    exact_full_indices.append(sample_index)
                if role_anchor is not None:
                    exact_roles.append(role_anchor)
                    exact_role_indices.append(sample_index)
            metadata = {'pair_id': pair_id, 'split': split, 'family': family, 'records': records}
            temporary = shard_dir / (shard_name + '.tmp.' + str(os.getpid()))
            with temporary.open('xb') as f:
                np.savez(f, metadata=np.frombuffer(json.dumps(metadata, ensure_ascii=False).encode('utf8'), dtype=np.uint8),
                         full_sketches=np.stack(full_sketches), role_sketches=np.stack(all_role_sketches),
                         role_sample_indices=np.asarray(role_sample_indices, dtype=np.int8),
                         exact_full=np.stack(exact_full) if exact_full else np.empty((0, 0), dtype=np.float32),
                         exact_full_indices=np.asarray(exact_full_indices, dtype=np.int8),
                         exact_roles=np.stack(exact_roles) if exact_roles else np.empty((0, 0), dtype=np.float32),
                         exact_role_indices=np.asarray(exact_role_indices, dtype=np.int8))
            os.replace(temporary, shard)
            completed += 1
            processed_now += 1
            now = time.monotonic()
            if now - last_update >= 20:
                status = {'status': 'running', 'completed_groups': completed, 'total_groups': prepared['groups'],
                          'processed_this_session': processed_now, 'elapsed_seconds': round(now - started, 1),
                          'split': split, 'family': family, 'pid': os.getpid(),
                          'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3)}
                write_json_atomic(base / 'gradient_status.json', status)
                print('GRADIENT_PROGRESS', json.dumps(status), flush=True)
                last_update = now
    if completed != prepared['groups']:
        raise ValueError('group count mismatch')
    manifest = {'status': 'complete_unreviewed_gradient_observation', 'groups': completed,
                'samples': completed * 4, 'family_counts': [{'keys': list(k), 'count': v} for k, v in sorted(counts.items())],
                'provenance': provenance, 'coordinates_sha256': digest(coordinate_path),
                'trainable_parameters': size, 'projection_dimensions': dim, 'gpu': torch.cuda.get_device_name(0),
                'torch_version': torch.__version__, 'sketch_note': 'one shared fixed CountSketch; validate against exact anchor vectors',
                'elapsed_seconds_current_session': round(time.monotonic() - started, 1),
                'limitations': ['One existing checkpoint and Q/V LoRA parameter space, no optimizer updates.',
                                'Teacher-forced target loss is not an observation of latent reasoning or model-generated correctness.',
                                'Character span roles are automatic, boundary tokens are separate.',
                                'Format, content, label and language confounding remains; data are not independent human-reviewed.',
                                'Near duplicates and pretraining exposure are not ruled out.']}
    write_json_atomic(partial / 'manifest.json', manifest)
    os.replace(partial, out)
    write_json_atomic(base / 'gradient_status.json', {'status': 'complete', 'completed_groups': completed,
                                                       'total_groups': prepared['groups'], 'pid': os.getpid()})
    print('GRADIENT_COMPLETE', json.dumps({'groups': completed, 'samples': completed * 4}), flush=True)


if __name__ == '__main__':
    main()
