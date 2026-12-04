#!/usr/bin/env python3
"""Record span-position by MLP-channel/head gate derivatives, without role masks.

The gates are analysis instruments, not parameters to be trained. The loss is
the full reference continuation NLL, so the signals are hypotheses about local
influence, not proof of cognitive function. Final-test data are not used.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

from observe import ROOT, load_data, save_npz, sha, write_json

CONFIG = ROOT / 'configs/training/position_structure_probe_v0_1.json'


def spans_for(prompt, n_tokens, width):
    """Partition each sequence side by position only; no answer-role labels."""
    spans = []
    # The final input position is never used as a prediction context.
    for side, begin, end in (('input', 0, prompt), ('continuation_context', prompt, n_tokens - 1)):
        for start in range(begin, end, width):
            spans.append({'side': side, 'start': start, 'end': min(start + width, end)})
    if not spans:
        raise ValueError('no model positions to observe')
    return spans


def observe_one(model, layers, heads, channels, row, width, active):
    enc = row['tokenized']
    ids, prompt = enc['input_ids'], enc['prompt_length']
    spans = spans_for(prompt, len(ids), width)
    position_span = torch.empty(len(ids), device='cuda', dtype=torch.long)
    for index, span in enumerate(spans):
        position_span[span['start']:span['end']] = index
    position_span[-1] = len(spans) - 1  # its loss gradient is zero under causal LM
    gate_mlp = [torch.ones((len(spans), channels), device='cuda', dtype=torch.float32, requires_grad=True)
                for _ in layers]
    gate_head = [torch.ones((len(spans), heads), device='cuda', dtype=torch.float32, requires_grad=True)
                 for _ in layers]
    active.update({'position_span': position_span, 'gate_mlp': gate_mlp, 'gate_head': gate_head})
    inputs = torch.tensor([ids], device='cuda', dtype=torch.long)
    targets = torch.tensor(ids[prompt:], device='cuda', dtype=torch.long)
    output = model(input_ids=inputs, use_cache=False)
    logits = output.logits[0, prompt - 1:prompt - 1 + len(targets), :].float()
    loss = F.cross_entropy(logits, targets, reduction='mean')
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite task loss: ' + row['sample_id'])
    grads = torch.autograd.grad(loss, gate_mlp + gate_head, allow_unused=False)
    mlp = torch.stack([x.detach().float() for x in grads[:len(layers)]], dim=1).cpu().numpy()
    head = torch.stack([x.detach().float() for x in grads[len(layers):]], dim=1).cpu().numpy()
    if not np.isfinite(mlp).all() or not np.isfinite(head).all():
        raise ValueError('nonfinite local gate derivatives')
    meta = {key: row[key] for key in ('sample_id', 'pair_id', 'operation', 'split', 'task_family',
                                      'language', 'source_dataset', 'material_sha256', 'group_keys')}
    meta.update({'prompt_length': prompt, 'sequence_length': len(ids), 'spans': spans,
                 'input_ids': ids, 'full_reference_nll': float(loss.detach())})
    active.clear()
    del output, logits, loss, grads, gate_mlp, gate_head
    return meta, mlp, head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-tag', default='main')
    parser.add_argument('--max-groups', type=int, default=None)
    args = parser.parse_args()
    if not args.output_tag.replace('_', '').replace('-', '').isalnum():
        raise ValueError('invalid output tag')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source_cfg_path = ROOT / cfg['source_config']
    source_cfg = json.loads(source_cfg_path.read_text(encoding='utf8'))
    chosen = next(x for x in source_cfg['checkpoints'] if x['name'] == cfg['checkpoint'])
    if cfg['gpu_max_memory_fraction'] > .4 or not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable or requested fraction above 0.4')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    out = ROOT / cfg['output_directory'] / args.output_tag
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started = time.monotonic()
    try:
        ordered, _, manifest = load_data(source_cfg)
        selected = []
        for split, limit in (('candidate_train', cfg['train_groups_per_family']),
                             ('candidate_validation', cfg['development_groups_per_family'])):
            for family in cfg['families']:
                matches = [group for group in ordered if group[1] == split and group[2] == family]
                if len(matches) < limit:
                    raise ValueError('insufficient source groups')
                selected.extend(matches[:limit])
        if args.max_groups is not None:
            selected = selected[:args.max_groups]
        if not selected:
            raise ValueError('empty group selection')
        base = AutoModelForCausalLM.from_pretrained(ROOT / source_cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, ROOT / chosen['adapter'], is_trainable=False).eval()
        model.config.use_cache = False
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        layers = model.get_base_model().model.layers
        channels, heads = int(model.config.intermediate_size), int(model.config.num_attention_heads)
        active, hooks = {}, []
        for layer_index, layer in enumerate(layers):
            def mlp_hook(module, call_args, index=layer_index):
                x = call_args[0]
                multiplier = active['gate_mlp'][index][active['position_span']].unsqueeze(0).to(x.dtype)
                return (x * multiplier, *call_args[1:])
            def head_hook(module, call_args, index=layer_index):
                x = call_args[0]
                if x.shape[-1] % heads:
                    raise ValueError('attention output width not divisible by heads')
                mult = active['gate_head'][index][active['position_span']].repeat_interleave(x.shape[-1] // heads, dim=-1)
                return (x * mult.unsqueeze(0).to(x.dtype), *call_args[1:])
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mlp_hook))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(head_hook))
        manifest_out = {'status': 'running', 'checkpoint': cfg['checkpoint'],
            'adapter_sha256': sha(ROOT / chosen['adapter'] / 'adapter_model.safetensors'),
            'config_sha256': sha(CONFIG), 'source_config_sha256': sha(source_cfg_path),
            'source_manifest_sha256': sha(ROOT / source_cfg['data_directory'] / 'manifest.json'),
            'script_sha256': sha(Path(__file__)), 'groups': len(selected),
            'groups_by_split_and_family': {f'{s}/{f}': n for (s, f), n in Counter((x[1], x[2]) for x in selected).items()},
            'layers': len(layers), 'mlp_channels_per_layer': channels, 'attention_heads_per_layer': heads,
            'span_selection': 'contiguous token windows, no role or answer-label mask',
            'gate_formula': 'd full-reference-NLL / d positional channel or head multiplicative gate, evaluated at one',
            'limitations': ['Static gate derivative is local sensitivity, not a parameter update or proof of a function circuit.',
                            'Reference outputs, prompt wording and data families can confound operation.',
                            'Candidate references are not fully human-reviewed; no final-test examples used.',
                            'Non-overlapping windows are observation units and need not coincide with operation boundaries.']}
        write_json(out / 'manifest.json', manifest_out)
        torch.cuda.reset_peak_memory_stats()
        for group_index, (_, split, family, pair_id, rows) in enumerate(selected):
            data, metadata = {}, []
            for row in rows:
                meta, mlp, head = observe_one(model, layers, heads, channels, row,
                                               cfg['contiguous_window_tokens'], active)
                data[row['operation'] + '_mlp'] = mlp
                data[row['operation'] + '_heads'] = head
                metadata.append(meta)
            name = f'group_{group_index:05d}'
            save_npz(out / (name + '.npz'), **data)
            write_json(out / (name + '.json'), {'split': split, 'family': family, 'pair_id': pair_id, 'views': metadata})
            state = {'status': 'running', 'completed_groups': group_index + 1, 'total_groups': len(selected),
                     'completed_views': (group_index + 1) * len(rows), 'latest_family': family,
                     'elapsed_seconds': round(time.monotonic() - started, 1),
                     'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                     'updated_utc': datetime.now(timezone.utc).isoformat()}
            write_json(out / 'status.json', state)
            print('POSITION_STRUCTURE_PROGRESS', json.dumps(state), flush=True)
        for hook in hooks:
            hook.remove()
        manifest_out.update({'status': 'complete_observation', 'elapsed_seconds': round(time.monotonic() - started, 1),
                             'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3)})
        write_json(out / 'manifest.json', manifest_out)
        write_json(out / 'status.json', manifest_out)
        print('POSITION_STRUCTURE_COMPLETE', json.dumps(manifest_out), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - started, 1)}
        write_json(out / 'failure.json', failure)
        write_json(out / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
