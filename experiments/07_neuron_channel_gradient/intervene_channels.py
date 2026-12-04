#!/usr/bin/env python3
"""Ablate train-selected channel gates on paired development task views."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from observe import load_data, sha, write_json

CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
L, C = 28, 6144
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('whole', 'span')


def masks_for(root, checkpoint):
    dest = root / 'analysis' / (checkpoint + '_final')
    summary = json.loads((dest / 'summary.json').read_text(encoding='utf8'))
    if summary['status'] != 'complete_exploratory':
        raise ValueError('channel analysis incomplete')
    masks, meta = {}, {}
    for mode in MODES:
        with np.load(dest / ('selected_positions_' + mode + '.npz'), allow_pickle=False) as selected, \
             np.load(dest / ('prototypes_' + mode + '.npz'), allow_pickle=False) as proto:
            positions = selected['indices'].copy()
            layer_counts = selected['layer_counts'].copy()
            prototypes = proto['global_prototype'].copy()
        differences = prototypes - (prototypes.sum(axis=0, keepdims=True) - prototypes) / 3.0
        for op in range(4):
            own = positions[op]
            other = (op + 1) % 4
            own_set = np.zeros(L * C, dtype=bool)
            own_set[own] = True
            other_parts, random_parts = [], []
            rng = np.random.default_rng(20261119 + op + (100 if mode == 'span' else 0))
            for layer in range(L):
                count = int(layer_counts[op, layer])
                if not count:
                    continue
                all_indices = np.arange(layer * C, (layer + 1) * C)
                available = all_indices[~own_set[all_indices]]
                if len(available) < count * 2:
                    raise ValueError('insufficient channel controls in layer')
                order = np.argsort(-np.abs(differences[other, available]), kind='stable')
                other_indices = available[order[:count]]
                other_set = np.zeros(L * C, dtype=bool)
                other_set[other_indices] = True
                random_pool = available[~other_set[available]]
                random_indices = rng.choice(random_pool, size=count, replace=False)
                other_parts.extend(other_indices.tolist())
                random_parts.extend(random_indices.tolist())
            controls = {'own': own, 'other': np.asarray(other_parts), 'random': np.asarray(random_parts)}
            for kind, index in controls.items():
                if len(index) != len(own) or not np.array_equal(np.bincount(index // C, minlength=L), layer_counts[op]):
                    raise ValueError('control count or layer distribution mismatch')
                mask = np.ones(L * C, dtype=np.float32)
                mask[index] = 0.
                masks[(mode, op, kind)] = torch.from_numpy(mask.reshape(L, C)).to(device='cuda', dtype=torch.bfloat16)
                meta[f'{mode}/{OPS[op]}/{kind}'] = {'channels': len(index), 'layer_counts': layer_counts[op].tolist(),
                    'other_operation': OPS[other] if kind == 'other' else None,
                    'indices_sha256': hashlib.sha256(np.asarray(index, dtype='<i8').tobytes()).hexdigest()}
    return masks, meta, sha(dest / 'summary.json')


def evaluate(model, row, active_mask, masks, op_index, cfg):
    encoded = row['tokenized']
    ids, prompt = encoded['input_ids'], encoded['prompt_length']
    labels = torch.tensor(ids[prompt:], dtype=torch.long, device='cuda')
    inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
    role = cfg['role_by_operation'][row['operation']]
    indices = [i for i, value in enumerate(encoded['target_roles']) if value == role]
    conditions = [('baseline', None)] + [
        (mode + '_' + kind, masks[(mode, op_index, kind)]) for mode in MODES for kind in ('own', 'other', 'random')]
    results = {}
    for name, mask in conditions:
        active_mask[0] = mask
        output = model(input_ids=inputs, use_cache=False)
        logits = output.logits[0, prompt - 1:prompt - 1 + len(labels), :].float()
        losses = F.cross_entropy(logits, labels, reduction='none')
        if not bool(torch.isfinite(losses).all()):
            raise ValueError('non-finite intervention loss')
        results[name] = {'whole_nll': float(losses.mean()),
                         'span_mean_nll': float(losses[indices].mean()) if indices else None}
        del output, logits, losses
    active_mask[0] = None
    return {'sample_id': row['sample_id'], 'operation': row['operation'], 'target_role': role,
            'target_tokens': len(labels), 'strict_role_tokens': len(indices), 'conditions': results}


def summarize(records):
    buckets = defaultdict(list)
    for group in records:
        for sample in group['views']:
            for select_mode in MODES:
                for metric in ('whole_nll', 'span_mean_nll'):
                    base = sample['conditions']['baseline'][metric]
                    if base is None:
                        continue
                    vals = {kind: sample['conditions'][select_mode + '_' + kind][metric] - base
                            for kind in ('own', 'other', 'random')}
                    vals['own_minus_random'] = vals['own'] - vals['random']
                    vals['own_minus_other'] = vals['own'] - vals['other']
                    for label, value in vals.items():
                        buckets[(group['task_family'], sample['operation'], select_mode, metric, label)].append(value)
                        buckets[('ALL', sample['operation'], select_mode, metric, label)].append(value)
    out = []
    for key, values in sorted(buckets.items()):
        x = np.asarray(values, dtype=np.float64)
        out.append({'keys': list(key), 'n_material_groups': len(x), 'mean': float(x.mean()),
                    'median': float(np.median(x)), 'p05': float(np.quantile(x, .05)),
                    'p95': float(np.quantile(x, .95))})
    return out


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    ordered, _, _ = load_data(cfg)
    dev = [item for item in ordered if item[1] == 'candidate_validation']
    if len(dev) != 500:
        raise ValueError('expected 500 development materials')
    root = ROOT / cfg['output_directory']
    dest = root / 'channel_interventions_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir()
    started = time.monotonic()
    try:
        for checkpoint in cfg['checkpoints']:
            free, _ = torch.cuda.mem_get_info()
            if free < cfg['gpu_min_free_gib'] * 1024**3:
                raise RuntimeError('insufficient free GPU memory at intervention checkpoint start')
            name = checkpoint['name']
            out = dest / name
            out.mkdir()
            masks, mask_meta, source_hash = masks_for(root, name)
            write_json(out / 'mask_manifest.json', {'masks': mask_meta, 'analysis_summary_sha256': source_hash,
                       'gate_value': 0, 'random_seed': 20261119,
                       'control_definition': 'other and random positions are disjoint from own and have identical per-layer counts'})
            model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
            model.config.use_cache = False
            model = PeftModel.from_pretrained(model, ROOT / checkpoint['adapter'], is_trainable=False).eval()
            model.config.use_cache = False
            layers = model.get_base_model().model.layers
            if len(layers) != L or int(model.config.intermediate_size) != C:
                raise ValueError('unexpected architecture')
            active = [None]
            hooks = []
            for index, layer in enumerate(layers):
                def apply_gate(module, args, layer_index=index):
                    if active[0] is None:
                        return args
                    return (args[0] * active[0][layer_index], *args[1:])
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(apply_gate))
            rows = []
            with (out / 'per_group.jsonl').open('x', encoding='utf8') as stream, torch.inference_mode():
                for _, split, family, pair_id, views in dev:
                    results = [evaluate(model, row, active, masks, op, cfg) for op, row in enumerate(views)]
                    record = {'pair_id': pair_id, 'task_family': family, 'language': views[0]['language'],
                              'source_dataset': views[0]['source_dataset'], 'views': results}
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
                    rows.append(record)
                    if len(rows) % 10 == 0 or len(rows) == len(dev):
                        state = {'status': 'running', 'checkpoint': name, 'groups_completed': len(rows),
                                 'groups_total': len(dev), 'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                                 'updated_utc': datetime.now(timezone.utc).isoformat()}
                        write_json(dest / 'status.json', state)
                        print('CHANNEL_INTERVENTION_PROGRESS', json.dumps(state), flush=True)
            for hook in hooks:
                hook.remove()
            del model, masks, hooks
            torch.cuda.empty_cache()
            write_json(out / 'summary.json', {'status': 'complete_exploratory', 'checkpoint': name,
                'groups': len(rows), 'operations': list(OPS), 'summaries': summarize(rows),
                'mask_manifest_sha256': sha(out / 'mask_manifest.json'), 'per_group_sha256': sha(out / 'per_group.jsonl'),
                'limitations': ['Fixed gate ablation is a direct model intervention, not a training experiment.',
                    'Teacher-forced reference NLL does not measure generated answer correctness.',
                    'Data, output formats and token labels remain confounded with operation.',
                    'Training-only position selection and dev evaluation do not remove shared template effects.',
                    'There is one random control draw and one fixed model state per checkpoint.',
                    'Automatic span labels and candidate references are not fully human-reviewed.']})
        result = {'status': 'complete_exploratory', 'checkpoints': [x['name'] for x in cfg['checkpoints']],
                  'groups_per_checkpoint': len(dev), 'elapsed_seconds': round(time.monotonic() - started, 2),
                  'updated_utc': datetime.now(timezone.utc).isoformat()}
        write_json(dest / 'result.json', result)
        write_json(dest / 'status.json', result)
        print('CHANNEL_INTERVENTION_COMPLETE', json.dumps(result), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'updated_utc': datetime.now(timezone.utc).isoformat()}
        write_json(dest / 'failure.json', failure)
        write_json(dest / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
