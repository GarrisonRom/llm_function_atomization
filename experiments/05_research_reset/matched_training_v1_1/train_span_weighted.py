#!/usr/bin/env python3
"""Train one matched functional-span or random-span intervention.

Use the ordinary SFT configuration and data; change only per-token weighting.
The focus and random masks have the same token counts and eligible samples.
Unmatched samples remain ordinary SFT. No dev/test answers are read.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def vector(params, gradients=False):
    parts = []
    for p in params:
        v = p.grad if gradients else p.detach()
        parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=p.device) if v is None
                     else v.detach().float().reshape(-1))
    result = torch.cat(parts)
    if not bool(torch.isfinite(result).all()):
        raise ValueError('non-finite parameter or gradient vector')
    return result


def projection(value, buckets, signs, dimension):
    result = torch.zeros(dimension, dtype=torch.float32, device=value.device)
    result.scatter_add_(0, buckets, value * signs)
    return result


def save_npz(path, **arrays):
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def checkpoint(dest, step, epoch, model):
    directory = dest / 'checkpoints' / f'step_{step:04d}'
    temporary = directory.with_name(directory.name + '.partial')
    if directory.exists() or temporary.exists():
        raise FileExistsError(directory)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / 'adapter', safe_serialization=True)
    (temporary / 'metadata.json').write_text(json.dumps({'step': step, 'completed_epoch': epoch,
        'note': 'adapter snapshot for evaluation/diagnostics; optimizer resume is not implemented'}, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    parser.add_argument('--condition', choices=('focus', 'random'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op = args.operation
    if op not in ('judge', 'choose', 'change'):
        raise ValueError('invalid operation')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError(f'insufficient free GPU memory: {free / 1024**3:.2f} GiB')
    if cfg['gpu_max_memory_fraction'] > 0.5:
        raise ValueError('unexpected GPU memory limit')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)

    data = ROOT / cfg['data_directory']
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    source = data / f'train_{op}.jsonl.gz'
    if manifest['status'] != 'complete_candidate_labels_unreviewed' or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('training data provenance mismatch')
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 2500 or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('unexpected number of training samples')
    for row in rows:
        enc = row['tokenized']
        if row['operation'] != op or row['split'] != 'candidate_train':
            raise ValueError('wrong operation or split')
        if enc['prompt_length'] <= 0 or len(enc['input_ids']) - enc['prompt_length'] != len(enc['target_roles']):
            raise ValueError('invalid target token alignment')
    mask_dir = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/span_masks_v1_1'
    mask_manifest_path = mask_dir / 'manifest.json'
    mask_manifest = json.loads(mask_manifest_path.read_text(encoding='utf8'))
    mask_source = mask_dir / f'{op}.jsonl.gz'
    if (mask_manifest['status'] != 'complete_automatic_spans_unreviewed'
            or mask_manifest['training_config_sha256'] != sha(CONFIG)
            or mask_manifest['files'][mask_source.name]['sha256'] != sha(mask_source)
            or mask_manifest['files'][mask_source.name]['source_sha256'] != sha(source)):
        raise ValueError('span mask provenance mismatch')
    with gzip.open(mask_source, 'rt', encoding='utf8') as stream:
        mask_rows = [json.loads(line) for line in stream]
    masks = {row['sample_id']: row for row in mask_rows}
    if len(masks) != len(rows) or set(masks) != {row['sample_id'] for row in rows}:
        raise ValueError('span mask sample mismatch')
    for row in rows:
        item = masks[row['sample_id']]
        if item['target_tokens'] != len(row['tokenized']['target_roles']):
            raise ValueError('span mask token count mismatch')
    strength = 0.5
    dest = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/span_interventions_v1_1' / args.condition / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    (dest / 'sketches').mkdir()
    started = time.monotonic()
    try:
        seed = int(cfg['seed'])
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model_dir = ROOT / cfg['model']
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'],
                    lora_dropout=cfg['lora_dropout'], target_modules=cfg['target_modules'], bias='none',
                    task_type=TaskType.CAUSAL_LM))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not named or any(not any('.' + part + '.' in name for part in cfg['target_modules']) for name, _ in named):
            raise ValueError('unexpected trainable parameter set')
        params = [p for _, p in named]
        size = sum(p.numel() for p in params)
        coordinates = [{'name': n, 'shape': list(p.shape), 'elements': p.numel()} for n, p in named]
        (dest / 'parameter_coordinates.json').write_text(json.dumps(coordinates, indent=2) + '\n', encoding='utf8')
        generator = torch.Generator(device='cuda').manual_seed(cfg['gradient_sketch_seed'])
        dim = cfg['gradient_sketch_dimensions']
        buckets = torch.randint(dim, (size,), generator=generator, dtype=torch.int64, device='cuda')
        signs = torch.randint(2, (size,), generator=generator, dtype=torch.int8, device='cuda').float().mul_(2).sub_(1)
        optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        checkpoint(dest, 0, 0, model)
        effective = cfg['micro_batch_size'] * cfg['gradient_accumulation_steps']
        if cfg['micro_batch_size'] != 1 or effective != 8:
            raise ValueError('unexpected effective batch')
        epoch_steps = math.ceil(len(rows) / effective)
        expected_steps = epoch_steps * cfg['train_epochs']
        exact_steps = {1, epoch_steps, expected_steps}
        sketches, update_sketches, step_indices = [], [], []
        exact_grad, exact_update, exact_indices = [], [], []
        step, seen, token_count, clipped, intervention_samples = 0, 0, 0, 0, 0
        order_hash = hashlib.sha256()
        train_started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        def flush_sketches():
            if not step_indices:
                return
            path = dest / 'sketches' / f'steps_{step_indices[0]:04d}_{step_indices[-1]:04d}.npz'
            save_npz(path, steps=np.asarray(step_indices, dtype=np.int32),
                     preclip_gradient=np.stack(sketches), actual_update=np.stack(update_sketches))
            sketches.clear(); update_sketches.clear(); step_indices.clear()

        with (dest / 'train_log.jsonl').open('x', encoding='utf8', newline='\n') as log:
            for epoch in range(cfg['train_epochs']):
                order = list(range(len(rows)))
                random.Random(seed + epoch).shuffle(order)
                window = cfg['sort_window']
                order = [i for j in range(0, len(order), window)
                         for i in sorted(order[j:j+window], key=lambda ix: len(rows[ix]['tokenized']['input_ids']))]
                for offset in range(0, len(order), effective):
                    batch = order[offset:offset+effective]
                    optimizer.zero_grad(set_to_none=True)
                    total_loss, ordinary_loss, target_tokens = 0.0, 0.0, 0
                    active_in_batch = 0
                    sample_ids = []
                    for ix in batch:
                        row = rows[ix]
                        enc = row['tokenized']
                        ids = enc['input_ids']
                        prompt = enc['prompt_length']
                        inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
                        labels = torch.tensor(ids[prompt:], dtype=torch.long, device='cuda')
                        result = model(input_ids=inputs, use_cache=False)
                        logits = result.logits[0, prompt-1:prompt-1+len(labels), :].float()
                        token_losses = F.cross_entropy(logits, labels, reduction='none')
                        item = masks[row['sample_id']]
                        if item['eligibility'] == 'eligible':
                            mask = item['epoch_masks'][epoch]
                            if mask['epoch'] != epoch:
                                raise ValueError('span mask epoch mismatch')
                            eligible = mask['eligible_indices']
                            chosen = mask['focus_indices'] if args.condition == 'focus' else mask['random_indices']
                            if (len(chosen) != item['strict_focus_tokens'] or not chosen
                                    or len(set(chosen)) != len(chosen) or not set(chosen).issubset(set(eligible))
                                    or max(eligible) >= len(labels)):
                                raise ValueError('invalid matched span mask')
                            fraction = len(chosen) / len(eligible)
                            weights = torch.ones_like(token_losses)
                            weights[eligible] -= strength * fraction
                            weights[chosen] += strength
                            if not bool(torch.all(weights > 0)) or not torch.allclose(
                                    weights.sum(), torch.tensor(float(len(labels)), device='cuda'), rtol=1e-6, atol=1e-5):
                                raise ValueError('invalid normalized span weights')
                            loss = (token_losses * weights).mean()
                            active_in_batch += 1
                        else:
                            loss = token_losses.mean()
                        if not bool(torch.isfinite(loss)):
                            raise ValueError('non-finite sample loss')
                        (loss / len(batch)).backward()
                        total_loss += float(loss.detach())
                        ordinary_loss += float(token_losses.detach().mean())
                        target_tokens += len(labels)
                        sample_ids.append(row['sample_id'])
                        order_hash.update((row['sample_id'] + '\n').encode('utf8'))
                        del result, logits, loss, token_losses, inputs, labels
                    pre = vector(params, gradients=True)
                    before = vector(params)
                    flat_norm = float(torch.linalg.vector_norm(pre))
                    if not math.isfinite(flat_norm):
                        raise ValueError('non-finite training gradient norm')
                    torch_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
                    # clip_grad_norm_ reduces per-tensor norms; the result can
                    # differ slightly from a flattened GPU reduction. The former
                    # is the norm actually used by the clipping implementation.
                    if not math.isclose(flat_norm, torch_norm, rel_tol=1e-4, abs_tol=1e-6):
                        raise ValueError('pre-clip norm mismatch')
                    scale = min(1.0, cfg['clip_threshold'] / (torch_norm + 1e-6))
                    clipped += int(torch_norm > cfg['clip_threshold'])
                    optimizer.step()
                    delta = vector(params) - before
                    delta_norm = float(torch.linalg.vector_norm(delta))
                    dot = float(torch.dot(pre, -delta))
                    cosine = dot / (flat_norm * delta_norm) if flat_norm > 0 and delta_norm > 0 else None
                    step += 1; seen += len(batch); token_count += target_tokens; intervention_samples += active_in_batch
                    sketches.append(projection(pre, buckets, signs, dim).cpu().numpy())
                    update_sketches.append(projection(delta, buckets, signs, dim).cpu().numpy())
                    step_indices.append(step)
                    if step in exact_steps:
                        exact_grad.append(pre.cpu().numpy()); exact_update.append(delta.cpu().numpy()); exact_indices.append(step)
                    record = {'step': step, 'epoch': epoch + 1, 'sample_ids': sample_ids,
                              'examples_in_step': len(batch), 'examples_seen': seen,
                              'target_tokens_in_step': target_tokens, 'sample_mean_nll': ordinary_loss / len(batch),
                              'weighted_sample_mean_loss': total_loss / len(batch),
                              'intervened_samples_in_step': active_in_batch,
                              'preclip_gradient_l2': torch_norm, 'flat_preclip_gradient_l2': flat_norm,
                              'clip_scale': scale, 'actual_update_l2': delta_norm,
                              'update_vs_negative_preclip_gradient_cosine': cosine,
                              'learning_rate': optimizer.param_groups[0]['lr'],
                              'allocated_gib': torch.cuda.memory_allocated() / 1024**3,
                              'reserved_gib': torch.cuda.memory_reserved() / 1024**3,
                              'elapsed_seconds': round(time.monotonic() - train_started, 3)}
                    log.write(json.dumps(record, ensure_ascii=False) + '\n'); log.flush()
                    if len(step_indices) >= cfg['telemetry_shard_steps']:
                        flush_sketches()
                    if step == 1 or step % 32 == 0:
                        print('MATCHED_SPAN_TRAIN', args.condition, op, json.dumps({k: record[k] for k in
                              ('step', 'sample_mean_nll', 'preclip_gradient_l2', 'clip_scale', 'elapsed_seconds')}), flush=True)
                    del pre, before, delta
                checkpoint(dest, step, epoch + 1, model)
            flush_sketches()
        if step != expected_steps or seen != 5000 or exact_indices != sorted(exact_steps):
            raise ValueError('incomplete training or anchor collection')
        save_npz(dest / 'exact_telemetry_anchors.npz', steps=np.asarray(exact_indices, dtype=np.int32),
                 preclip_gradient=np.stack(exact_grad), actual_update=np.stack(exact_update))
        model.save_pretrained(dest / 'adapter', safe_serialization=True)
        weights = sorted(model_dir.glob('*.safetensors'))
        result = {'status': 'complete', 'operation': op, 'training_method': 'matched_span_weighted_lora_sft',
                  'condition': args.condition, 'weight_strength': strength, 'intervened_sample_visits': intervention_samples,
                  'mask_sha256': sha(mask_source), 'mask_manifest_sha256': sha(mask_manifest_path),
                  'seed': seed, 'train_samples': len(rows), 'examples_seen': seen, 'optimizer_steps': step,
                  'target_tokens_seen': token_count, 'clipped_steps': clipped,
                  'training_order_sha256': order_hash.hexdigest(), 'data_sha256': sha(source),
                  'data_manifest_sha256': sha(manifest_path), 'config_sha256': sha(CONFIG),
                  'training_script_sha256': sha(Path(__file__)),
                  'model_config_sha256': sha(model_dir / 'config.json'),
                  'model_weight_files': [{'name': p.name, 'bytes': p.stat().st_size} for p in weights],
                  'coordinate_sha256': sha(dest / 'parameter_coordinates.json'),
                  'trainable_parameters': size, 'optimizer': 'AdamW', 'train_seconds': round(time.monotonic() - train_started, 2),
                  'elapsed_including_load_seconds': round(time.monotonic() - started, 2),
                  'peak_allocated_gib_training': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'peak_reserved_gib_training': round(torch.cuda.max_memory_reserved() / 1024**3, 3),
                  'gpu_free_gib_at_start': round(free / 1024**3, 3),
                  'gpu_total_gib': round(total / 1024**3, 3), 'gpu': torch.cuda.get_device_name(0),
                  'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
                  'dtype': 'bfloat16', 'exact_anchor_steps': exact_indices, 'limitations': cfg['limitations']}
        (dest / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('MATCHED_SPAN_COMPLETE', args.condition, op, json.dumps({'steps': step, 'train_samples': len(rows),
              'seconds': result['train_seconds'], 'peak_allocated_gib': result['peak_allocated_gib_training']}), flush=True)
    except BaseException as exc:
        # Preserve the incomplete directory and any saved telemetry; do not claim a completed run.
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
