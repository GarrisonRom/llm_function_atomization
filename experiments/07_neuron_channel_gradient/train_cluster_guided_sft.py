#!/usr/bin/env python3
"""Train one matched specialist while recording real gradients and AdamW updates."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import traceback

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def flat(params, grad=False):
    value = torch.cat([torch.zeros(p.numel(), dtype=torch.float32, device=p.device)
                       if grad and p.grad is None else
                       (p.grad if grad else p.detach()).detach().float().reshape(-1) for p in params])
    if not bool(torch.isfinite(value).all()):
        raise ValueError('non-finite gradient or parameter')
    return value


def sketch(value, buckets, signs, dimension):
    out = torch.zeros(dimension, dtype=torch.float32, device=value.device)
    out.scatter_add_(0, buckets, value * signs)
    return out


def save_npz(path, **arrays):
    temp = path.with_name(path.name + '.partial')
    with temp.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def checkpoint(dest, step, epoch, model):
    folder = dest / 'checkpoints' / f'step_{step:04d}'
    temp = folder.with_name(folder.name + '.partial')
    if folder.exists() or temp.exists():
        raise FileExistsError(folder)
    temp.mkdir(parents=True)
    model.save_pretrained(temp / 'adapter', safe_serialization=True)
    (temp / 'metadata.json').write_text(json.dumps({'step': step, 'completed_epoch': epoch,
        'note': 'adapter snapshot; optimizer resume is not supported'}, indent=2) + '\n', encoding='utf8')
    os.replace(temp, folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', required=True)
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op, condition = args.operation, args.condition
    if op not in cfg['operations'] or condition not in cfg['conditions']:
        raise ValueError('unknown operation or condition')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError(f'insufficient free GPU memory: {free / 1024**3:.2f} GiB')
    if cfg['gpu_max_memory_fraction'] > 0.45:
        raise ValueError('GPU limit exceeds agreed fraction')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    run = ROOT / cfg['run_directory']
    plan = run / 'plan'
    plan_summary = json.loads((plan / 'summary.json').read_text(encoding='utf8'))
    if (plan_summary['status'] != 'complete' or plan_summary['config_sha256'] != sha(CONFIG)
            or plan_summary['weights_sha256'] != sha(plan / 'weights.jsonl')):
        raise ValueError('plan provenance mismatch')
    adapter = ROOT / cfg['initial_adapter']
    if sha(adapter / 'adapter_model.safetensors') != plan_summary['initial_adapter_weights_sha256']:
        raise ValueError('initial adapter changed')
    source = ROOT / cfg['data_directory'] / f'train_{op}.jsonl.gz'
    if sha(source) != plan_summary['data_sha256_by_operation'][op]:
        raise ValueError('training source changed')
    weights = {}
    with (plan / 'weights.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['operation'] == op:
                if row['sample_id'] in weights:
                    raise ValueError('duplicate plan sample')
                weights[row['sample_id']] = row
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != cfg['train_samples_per_operation']
            or len({r['sample_id'] for r in rows}) != len(rows)
            or {r['sample_id'] for r in rows} != set(weights)):
        raise ValueError('training data and weights do not match')
    weight_key = 'weight_' + condition
    if any(not math.isfinite(weights[r['sample_id']][weight_key]) or weights[r['sample_id']][weight_key] <= 0 for r in rows):
        raise ValueError('invalid sample weight')
    dest = run / 'training' / condition / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    (dest / 'sketches').mkdir()
    started = time.monotonic()
    try:
        seed = int(cfg['seed'])
        model_dir = ROOT / cfg['model']
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        coordinates, offset = [], 0
        for name, p in named:
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', name)
            if not match:
                raise ValueError('unexpected trainable parameter: ' + name)
            coordinates.append({'name': name, 'shape': list(p.shape), 'elements': p.numel(),
                                'start': offset, 'end': offset + p.numel(), 'layer': int(match.group(1)),
                                'module': match.group(2), 'lora_factor': match.group(3)})
            offset += p.numel()
        if not coordinates or {r['layer'] for r in coordinates} != set(range(28)):
            raise ValueError('unexpected LoRA structure')
        (dest / 'parameter_coordinates.json').write_text(json.dumps(coordinates, indent=2) + '\n', encoding='utf8')
        params = [p for _, p in named]
        gen = torch.Generator(device='cpu').manual_seed(cfg['telemetry_seed'])
        dim = cfg['telemetry_sketch_dimension']
        buckets = torch.randint(dim, (offset,), generator=gen, dtype=torch.int64).to('cuda')
        signs = torch.randint(2, (offset,), generator=gen, dtype=torch.int8).float().mul_(2).sub_(1).to('cuda')
        optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        # Reset training RNG after model/adapter loading so all conditions start identically.
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        checkpoint(dest, 0, 0, model)
        effective = cfg['gradient_accumulation_steps']
        epoch_steps = math.ceil(len(rows) / effective)
        expected_steps = epoch_steps * cfg['train_epochs']
        exact_steps = {1, epoch_steps, expected_steps}
        sketches, updates, indices, anchors_g, anchors_u, anchor_indices = [], [], [], [], [], []
        step, seen, tokens, clipped = 0, 0, 0, 0
        order_hash = hashlib.sha256()
        torch.cuda.reset_peak_memory_stats()
        train_started = time.monotonic()

        def flush():
            if indices:
                save_npz(dest / 'sketches' / f'steps_{indices[0]:04d}_{indices[-1]:04d}.npz',
                         steps=np.asarray(indices, dtype=np.int32), preclip_gradient=np.stack(sketches),
                         actual_update=np.stack(updates))
                sketches.clear(); updates.clear(); indices.clear()

        with (dest / 'train_log.jsonl').open('x', encoding='utf8', newline='\n') as log:
            for epoch in range(cfg['train_epochs']):
                order = list(range(len(rows)))
                random.Random(seed + epoch).shuffle(order)
                window = cfg['sort_window']
                order = [i for j in range(0, len(order), window)
                         for i in sorted(order[j:j+window], key=lambda ix: len(rows[ix]['tokenized']['input_ids']))]
                for start in range(0, len(order), effective):
                    batch = order[start:start+effective]
                    optimizer.zero_grad(set_to_none=True)
                    losses, weighted_losses, batch_weights, ids_seen = [], [], [], []
                    target_tokens = 0
                    for index in batch:
                        row = rows[index]
                        enc = row['tokenized']
                        token_ids, prompt = enc['input_ids'], enc['prompt_length']
                        if prompt <= 0 or len(token_ids) <= prompt:
                            raise ValueError('invalid tokenized sample')
                        inputs = torch.tensor([token_ids], dtype=torch.long, device='cuda')
                        labels = torch.tensor(token_ids[prompt:], dtype=torch.long, device='cuda')
                        output = model(input_ids=inputs, use_cache=False)
                        logits = output.logits[0, prompt-1:prompt-1+len(labels), :].float()
                        loss = F.cross_entropy(logits, labels, reduction='mean')
                        if not bool(torch.isfinite(loss)):
                            raise ValueError('non-finite training loss')
                        weight = float(weights[row['sample_id']][weight_key])
                        # Divide by sample count, not weight sum: microbatch size is one.
                        (loss * weight / len(batch)).backward()
                        loss_value = float(loss.detach())
                        losses.append(loss_value); weighted_losses.append(loss_value * weight)
                        batch_weights.append(weight); ids_seen.append(row['sample_id'])
                        target_tokens += len(labels)
                        order_hash.update((row['sample_id'] + '\n').encode('utf8'))
                        del output, logits, loss, inputs, labels
                    pre = flat(params, grad=True)
                    before = flat(params)
                    pre_norm = float(torch.linalg.vector_norm(pre))
                    clip_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True))
                    if not math.isclose(pre_norm, clip_norm, rel_tol=1e-4, abs_tol=1e-6):
                        raise ValueError('preclip norms disagree')
                    scale = min(1.0, cfg['clip_threshold'] / (clip_norm + 1e-6))
                    clipped += int(clip_norm > cfg['clip_threshold'])
                    optimizer.step()
                    delta = flat(params) - before
                    update_norm = float(torch.linalg.vector_norm(delta))
                    cos = float(torch.dot(pre, -delta)) / (pre_norm * update_norm) if pre_norm and update_norm else None
                    # Per-tensor squared norms preserve layer/module locations; one device transfer per step.
                    parts = torch.stack([torch.stack((pre[c['start']:c['end']].square().sum(),
                                                     delta[c['start']:c['end']].square().sum()))
                                         for c in coordinates]).cpu().numpy()
                    grad_layer = np.zeros(28); update_layer = np.zeros(28)
                    grad_block = {'q_A': 0., 'q_B': 0., 'v_A': 0., 'v_B': 0.}
                    update_block = dict(grad_block)
                    for c, values in zip(coordinates, parts, strict=True):
                        grad_layer[c['layer']] += float(values[0]); update_layer[c['layer']] += float(values[1])
                        block = c['module'][0] + '_' + c['lora_factor']
                        grad_block[block] += float(values[0]); update_block[block] += float(values[1])
                    step += 1; seen += len(batch); tokens += target_tokens
                    sketches.append(sketch(pre, buckets, signs, dim).cpu().numpy())
                    updates.append(sketch(delta, buckets, signs, dim).cpu().numpy())
                    indices.append(step)
                    if step in exact_steps:
                        anchors_g.append(pre.cpu().numpy()); anchors_u.append(delta.cpu().numpy()); anchor_indices.append(step)
                    record = {'step': step, 'epoch': epoch + 1, 'sample_ids': ids_seen, 'sample_weights': batch_weights,
                              'examples_seen': seen, 'target_tokens_in_step': target_tokens,
                              'sample_mean_nll': sum(losses) / len(losses),
                              'weighted_sample_nll': sum(weighted_losses) / len(losses),
                              'preclip_gradient_l2': clip_norm, 'clip_scale': scale,
                              'actual_update_l2': update_norm, 'update_vs_negative_gradient_cosine': cos,
                              'gradient_layer_squared_norm': grad_layer.tolist(), 'update_layer_squared_norm': update_layer.tolist(),
                              'gradient_qv_ab_squared_norm': grad_block, 'update_qv_ab_squared_norm': update_block,
                              'allocated_gib': torch.cuda.memory_allocated() / 1024**3,
                              'reserved_gib': torch.cuda.memory_reserved() / 1024**3,
                              'elapsed_seconds': round(time.monotonic() - train_started, 3)}
                    log.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n'); log.flush()
                    if len(indices) >= 32:
                        flush()
                    if step == 1 or step % 32 == 0:
                        print('CLUSTER_SFT_PROGRESS', condition, op, json.dumps({k: record[k] for k in
                            ('step', 'sample_mean_nll', 'preclip_gradient_l2', 'clip_scale', 'elapsed_seconds')}), flush=True)
                    del pre, before, delta, parts
                checkpoint(dest, step, epoch + 1, model)
            flush()
        if step != expected_steps or seen != cfg['train_epochs'] * len(rows) or anchor_indices != sorted(exact_steps):
            raise ValueError('incomplete training or anchor collection')
        save_npz(dest / 'exact_telemetry_anchors.npz', steps=np.asarray(anchor_indices, dtype=np.int32),
                 preclip_gradient=np.stack(anchors_g), actual_update=np.stack(anchors_u))
        model.save_pretrained(dest / 'adapter', safe_serialization=True)
        result = {'status': 'complete', 'condition': condition, 'operation': op, 'seed': seed,
                  'train_samples': len(rows), 'examples_seen': seen, 'optimizer_steps': step,
                  'target_tokens_seen': tokens, 'clipped_steps': clipped,
                  'training_order_sha256': order_hash.hexdigest(), 'data_sha256': sha(source),
                  'initial_adapter_sha256': plan_summary['initial_adapter_weights_sha256'],
                  'config_sha256': sha(CONFIG), 'plan_sha256': sha(plan / 'summary.json'),
                  'weights_sha256': sha(plan / 'weights.jsonl'), 'script_sha256': sha(Path(__file__)),
                  'coordinate_sha256': sha(dest / 'parameter_coordinates.json'),
                  'adapter_sha256': sha(dest / 'adapter/adapter_model.safetensors'),
                  'trainable_parameters': offset, 'optimizer': 'AdamW',
                  'train_seconds': round(time.monotonic() - train_started, 2),
                  'elapsed_including_load_seconds': round(time.monotonic() - started, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 1024**3, 3),
                  'gpu_free_gib_at_start': round(free / 1024**3, 3),
                  'gpu_total_gib': round(total / 1024**3, 3), 'gpu': torch.cuda.get_device_name(0),
                  'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
                  'dtype': 'bfloat16', 'exact_anchor_steps': anchor_indices, 'limitations': cfg['limitations']}
        (dest / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('CLUSTER_SFT_COMPLETE', condition, op, json.dumps({'steps': step, 'seconds': result['train_seconds'],
              'peak_gib': result['peak_allocated_gib']}), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc()}
        (dest / 'failure.json').write_text(json.dumps(failure, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
