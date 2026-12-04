#!/usr/bin/env python3
"""Capture exact per-target-token LoRA gradients during a real SFT run.

The training targets come exclusively from the candidate_train corpus. Each
token gradient is a diagnostic decomposition of the same live training loss;
the optimizer is applied only to the ordinary accumulated SFT batch gradient.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, logging


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_sft_scaled_v0_2.json'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write('\n')
    os.replace(tmp, path)


def stable(*values: str) -> str:
    return hashlib.sha256('|'.join(values).encode('utf8')).hexdigest()


def flat(params, *, gradients=False):
    return torch.cat([torch.zeros(p.numel(), device=p.device, dtype=torch.float32)
                      if gradients and p.grad is None else
                      (p.grad if gradients else p.detach()).detach().float().reshape(-1)
                      for p in params])


def load_groups(cfg):
    data = ROOT / cfg['data_directory']
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest.get('status') != cfg['data_manifest_status']:
        raise ValueError('unexpected dataset status')
    grouped = defaultdict(dict)
    hashes = {}
    for op in cfg['operations']:
        path = data / f'train_{op}.jsonl.gz'
        digest = sha(path)
        if digest != manifest['files'][path.name]['sha256']:
            raise ValueError('source dataset hash mismatch: ' + path.name)
        hashes[path.name] = digest
        with gzip.open(path, 'rt', encoding='utf8') as source:
            for line in source:
                row = json.loads(line)
                if row['split'] != 'candidate_train' or row['operation'] != op:
                    raise ValueError('unexpected split or operation')
                if op in grouped[row['pair_id']]:
                    raise ValueError('duplicate material-operation view')
                enc = row['tokenized']
                if not 0 < enc['prompt_length'] < len(enc['input_ids']):
                    raise ValueError('empty prompt or target')
                if len(enc['input_ids']) - enc['prompt_length'] != len(enc['target_roles']):
                    raise ValueError('target token alignment mismatch')
                grouped[row['pair_id']][op] = row
    by_family = defaultdict(list)
    for pair_id, views in grouped.items():
        if set(views) != set(cfg['operations']):
            raise ValueError('incomplete matched material')
        rows = [views[op] for op in cfg['operations']]
        first = rows[0]
        if any(any(row[k] != first[k] for k in ('task_family', 'language', 'material_sha256', 'group_keys'))
               for row in rows):
            raise ValueError('material metadata differs across functions')
        if first['task_family'] in cfg['families']:
            by_family[first['task_family']].append((stable(cfg['selection_seed'], pair_id), pair_id, rows))
    for family in cfg['families']:
        by_family[family].sort(key=lambda entry: entry[0])
        if len(by_family[family]) < cfg['groups_per_family']:
            raise ValueError('insufficient matched groups for ' + family)
    selected = [(family, *by_family[family][i][1:])
                for i in range(cfg['groups_per_family']) for family in cfg['families']]
    return selected, {'manifest_sha256': sha(manifest_path), 'file_sha256': hashes}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    dest = ROOT / cfg['output_directory']
    if dest.exists():
        raise FileExistsError('refusing to overwrite ' + str(dest))
    if cfg['train_epochs'] != 1 or cfg['groups_per_batch'] != 8:
        raise ValueError('unexpected experiment contract')
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .45:
        raise RuntimeError('CUDA unavailable or memory fraction exceeds agreed limit')
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    random.seed(cfg['seed'])
    logging.set_verbosity_error()
    selected, provenance = load_groups(cfg)
    all_rows = [row for _, _, rows in selected for row in rows]
    target_tokens = sum(len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length'] for row in all_rows)
    # Q/V r=8 LoRA layers for Qwen3-1.7B; checked against actual parameters below.
    selected_params_expected = len(cfg['record_layers']) * (2 * 8 * 2048 + 8 * 2048 + 8 * 1024)
    estimated_bytes = target_tokens * selected_params_expected * 4
    disk_free = shutil.disk_usage(dest.parent).free
    min_remainder = cfg['disk_min_remaining_gib'] * 1024**3
    if disk_free < estimated_bytes + min_remainder:
        raise RuntimeError('insufficient disk space for complete capture and reserve')
    dest.mkdir(parents=True)
    (dest / 'sequences').mkdir()
    (dest / 'updates').mkdir()
    (dest / 'checkpoints').mkdir()
    started = time.monotonic()
    total_steps = math.ceil(len(selected) / cfg['groups_per_batch'])
    state = {'status': 'initializing', 'completed_steps': 0, 'total_steps': total_steps,
             'completed_sequences': 0, 'total_sequences': len(all_rows),
             'completed_target_tokens': 0, 'total_target_tokens': target_tokens,
             'estimated_raw_gradient_bytes': estimated_bytes, 'updated_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(dest / 'status.json', state)
    try:
        plan = {'experiment_id': cfg['experiment_id'], 'selection': cfg['selection_seed'],
                'source_provenance': provenance, 'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                'groups': [{'family': family, 'pair_id': pair_id,
                    'views': [{'operation': row['operation'], 'sample_id': row['sample_id'],
                        'language': row['language'], 'source_domain': row['source_domain'],
                        'analysis_partition': row['analysis_partition'],
                        'target_tokens': len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length']}
                        for row in rows]} for family, pair_id, rows in selected],
                'total_sequences': len(all_rows), 'total_target_tokens': target_tokens,
                'selected_parameter_count_expected': selected_params_expected,
                'estimated_raw_gradient_bytes': estimated_bytes,
                'known_limitations': cfg['limitations']}
        atomic_json(dest / 'plan.json', plan)
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'],
                    lora_dropout=cfg['lora_dropout'], target_modules=cfg['target_modules'], bias='none',
                    task_type=TaskType.CAUSAL_LM))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        chosen = []
        for name, p in named:
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', name)
            if not match:
                raise ValueError('unexpected trainable parameter: ' + name)
            if int(match.group(1)) in cfg['record_layers']:
                chosen.append((name, p))
        chosen_params = [p for _, p in chosen]
        size = sum(p.numel() for p in chosen_params)
        if size != selected_params_expected or len(chosen) != len(cfg['record_layers']) * 4:
            raise ValueError('selected parameter count or parameterization mismatch')
        coords, offset = [], 0
        for name, p in chosen:
            coords.append({'name': name, 'shape': list(p.shape), 'start': offset, 'end': offset + p.numel()})
            offset += p.numel()
        atomic_json(dest / 'parameter_coordinates.json', {'selected_count': size,
                    'total_trainable_count': sum(p.numel() for p in params), 'coordinates': coords})
        optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        model.save_pretrained(dest / 'checkpoints' / 'initial_adapter', safe_serialization=True)
        initial_adapter_sha = sha(dest / 'checkpoints' / 'initial_adapter' / 'adapter_model.safetensors')
        counts = Counter()
        completed_seq, completed_tokens = 0, 0
        last_progress = 0.0
        state['status'] = 'running'
        atomic_json(dest / 'status.json', state)
        with (dest / 'train_log.jsonl').open('x', encoding='utf8', newline='\n') as log:
            for batch_start in range(0, len(selected), cfg['groups_per_batch']):
                step = batch_start // cfg['groups_per_batch'] + 1
                batch_groups = selected[batch_start:batch_start + cfg['groups_per_batch']]
                batch = [row for _, _, rows in batch_groups for row in rows]
                batch_size = len(batch)
                optimizer.zero_grad(set_to_none=True)
                for sequence_index, row in enumerate(batch):
                    if shutil.disk_usage(dest).free < min_remainder:
                        raise RuntimeError('disk reserve reached; stopping before another sequence')
                    enc = row['tokenized']
                    ids, prompt = enc['input_ids'], enc['prompt_length']
                    targets = ids[prompt:]
                    sample_dir = dest / 'sequences' / f'step_{step:04d}_seq_{sequence_index:02d}'
                    sample_dir.mkdir()
                    meta = {'status': 'capturing', 'step': step, 'sequence_in_batch': sequence_index,
                            'batch_size': batch_size, 'sample_id': row['sample_id'], 'pair_id': row['pair_id'],
                            'operation': row['operation'], 'task_family': row['task_family'], 'language': row['language'],
                            'source_dataset': row['source_dataset'], 'group_keys': row['group_keys'],
                            'source_domain': row['source_domain'], 'analysis_partition': row['analysis_partition'],
                            'material_sha256': row['material_sha256'], 'prompt_tokens': prompt,
                            'target_tokens': len(targets), 'target_token_ids': targets,
                            'gradient_shape': [len(targets), size], 'gradient_dtype': 'float32',
                            'gradient_definition': cfg['gradient_definition'],
                            'batch_contribution_scale': 1.0 / (batch_size * len(targets)),
                            'selected_parameter_coordinates': '../../parameter_coordinates.json'}
                    atomic_json(sample_dir / 'metadata.json', meta)
                    partial = sample_dir / 'token_gradients.npy.partial'
                    gradient_file = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                                              shape=(len(targets), size))
                    input_ids = torch.tensor([ids], dtype=torch.long, device='cuda')
                    labels = torch.tensor(targets, dtype=torch.long, device='cuda')
                    output = model(input_ids=input_ids, use_cache=False)
                    logits = output.logits[0, prompt-1:prompt-1+len(targets), :].float()
                    losses = F.cross_entropy(logits, labels, reduction='none')
                    if not bool(torch.isfinite(losses).all()):
                        raise ValueError('nonfinite token loss')
                    np.save(sample_dir / 'token_losses.npy', losses.detach().cpu().numpy())
                    before = flat(chosen_params, gradients=True)
                    cpu_rng = torch.random.get_rng_state().clone()
                    gpu_rng = torch.cuda.get_rng_state().clone()
                    reconstruct = torch.zeros(size, device='cuda', dtype=torch.float32)
                    for token_index in range(len(targets)):
                        gradients = torch.autograd.grad(losses[token_index], chosen_params, retain_graph=True)
                        token_vector = torch.cat([g.detach().float().reshape(-1) for g in gradients])
                        if not bool(torch.isfinite(token_vector).all()):
                            raise ValueError('nonfinite per-token gradient')
                        gradient_file[token_index] = token_vector.cpu().numpy()
                        reconstruct.add_(token_vector, alpha=1.0 / (batch_size * len(targets)))
                        del gradients, token_vector
                        if (token_index + 1) % 32 == 0:
                            gradient_file.flush()
                        if time.monotonic() - last_progress >= cfg['progress_interval_seconds']:
                            state.update({'status': 'running', 'current_step': step, 'current_sequence': sequence_index,
                                'current_operation': row['operation'], 'current_family': row['task_family'],
                                'current_target_tokens_completed': token_index + 1,
                                'current_target_tokens_total': len(targets), 'completed_sequences': completed_seq,
                                'completed_target_tokens': completed_tokens, 'elapsed_seconds': round(time.monotonic()-started, 1),
                                'gpu_allocated_gib': round(torch.cuda.memory_allocated()/1024**3, 3),
                                'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                                'disk_free_gib': round(shutil.disk_usage(dest).free/1024**3, 1),
                                'updated_utc': datetime.now(timezone.utc).isoformat()})
                            atomic_json(dest / 'status.json', state)
                            print('ONLINE_SFT_PROGRESS', json.dumps(state, ensure_ascii=False), flush=True)
                            last_progress = time.monotonic()
                    if not torch.equal(cpu_rng, torch.random.get_rng_state()) or not torch.equal(gpu_rng, torch.cuda.get_rng_state()):
                        raise RuntimeError('diagnostic token gradients altered RNG state')
                    if not torch.equal(before, flat(chosen_params, gradients=True)):
                        raise RuntimeError('diagnostic token gradients altered accumulated .grad')
                    (losses.mean() / batch_size).backward()
                    after = flat(chosen_params, gradients=True)
                    delta = after - before
                    denominator = max(float(torch.linalg.vector_norm(delta)), 1e-30)
                    error = float(torch.linalg.vector_norm(reconstruct - delta)) / denominator
                    cosine_den = float(torch.linalg.vector_norm(reconstruct) * torch.linalg.vector_norm(delta))
                    reconstruction_cosine = float(torch.dot(reconstruct, delta) / cosine_den) if cosine_den else None
                    if not math.isfinite(error) or error > cfg['max_relative_gradient_reconstruction_error']:
                        raise RuntimeError('token gradient sum disagrees with actual SFT sample gradient: ' + str(error))
                    gradient_file.flush()
                    del gradient_file
                    os.replace(partial, sample_dir / 'token_gradients.npy')
                    meta.update({'status': 'complete_sequence', 'sample_mean_loss': float(losses.mean().detach()),
                                 'gradient_reconstruction_relative_error': error,
                                 'gradient_reconstruction_cosine': reconstruction_cosine,
                                 'gradient_file_bytes': (sample_dir / 'token_gradients.npy').stat().st_size})
                    atomic_json(sample_dir / 'metadata.json', meta)
                    completed_seq += 1
                    completed_tokens += len(targets)
                    counts[row['operation']] += 1
                    print('ONLINE_SFT_SEQUENCE', json.dumps({'step': step, 'sequence': sequence_index,
                          'operation': row['operation'], 'family': row['task_family'],
                          'target_tokens': len(targets), 'reconstruction_relative_error': error,
                          'completed_sequences': completed_seq, 'completed_target_tokens': completed_tokens},
                          ensure_ascii=False), flush=True)
                    del output, logits, losses, labels, input_ids, before, after, delta, reconstruct
                gradient = flat(params, gradients=True)
                before_update = flat(params)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
                scale = min(1.0, cfg['clip_threshold'] / (grad_norm + 1e-6))
                optimizer.step()
                actual_update = flat(params) - before_update
                np.savez(dest / 'updates' / f'step_{step:04d}.npz',
                         preclip_gradient=gradient.cpu().numpy(), actual_update=actual_update.cpu().numpy())
                record = {'step': step, 'groups': [pair_id for _, pair_id, _ in batch_groups],
                          'sample_ids': [r['sample_id'] for r in batch], 'batch_size': batch_size,
                          'preclip_gradient_l2': grad_norm, 'clip_scale': scale,
                          'actual_update_l2': float(torch.linalg.vector_norm(actual_update)),
                          'completed_sequences': completed_seq, 'completed_target_tokens': completed_tokens,
                          'elapsed_seconds': round(time.monotonic()-started, 1)}
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
                log.flush()
                if step % cfg['checkpoint_interval_steps'] == 0 or step == total_steps:
                    ckpt = dest / 'checkpoints' / f'step_{step:04d}'
                    ckpt.mkdir()
                    model.save_pretrained(ckpt / 'adapter', safe_serialization=True)
                    torch.save({'step': step, 'optimizer': optimizer.state_dict(),
                                'torch_rng_state': torch.random.get_rng_state(),
                                'cuda_rng_state': torch.cuda.get_rng_state(), 'python_rng_state': random.getstate()},
                               ckpt / 'training_state.pt')
                state.update({'completed_steps': step, 'completed_sequences': completed_seq,
                              'completed_target_tokens': completed_tokens, 'counts': dict(counts),
                              'elapsed_seconds': round(time.monotonic()-started, 1),
                              'updated_utc': datetime.now(timezone.utc).isoformat()})
                atomic_json(dest / 'status.json', state)
                print('ONLINE_SFT_STEP', json.dumps(record, ensure_ascii=False), flush=True)
                del gradient, before_update, actual_update
        report = {'status': 'complete', 'steps': total_steps, 'groups': len(selected),
                  'completed_sequences': completed_seq, 'completed_target_tokens': completed_tokens,
                  'counts': dict(counts), 'initial_adapter_sha256': initial_adapter_sha,
                  'plan_sha256': sha(dest / 'plan.json'), 'coordinate_sha256': sha(dest / 'parameter_coordinates.json'),
                  'train_log_sha256': sha(dest / 'train_log.jsonl'), 'config_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)), 'elapsed_seconds': round(time.monotonic()-started, 1),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'limitations': cfg['limitations']}
        atomic_json(dest / 'summary.json', report)
        state.update(report)
        atomic_json(dest / 'status.json', state)
        print('ONLINE_SFT_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'exception_type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        atomic_json(dest / 'failure.json', failure)
        state.update(failure)
        atomic_json(dest / 'status.json', state)
        raise


if __name__ == '__main__':
    main()
