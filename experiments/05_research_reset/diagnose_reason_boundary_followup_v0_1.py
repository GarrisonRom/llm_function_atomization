#!/usr/bin/env python3
"""Post-hoc diagnostic of token-boundary rules for generated reason spans."""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import build_controlled_function_gradient_v0_1 as build
import diagnose_controlled_function_gradient_v0_1 as controlled
import intervene_function_gradients_v0_1 as prior

PROTOCOL = ROOT/'docs/research/controlled_reason_boundary_followup_v0_1.md'
SOURCE = ROOT/'outputs/experiments/research_reset_v0_1/controlled_function_gradient_v0_1/diagnostic/summary.json'


def describe(values):
    found = [float(x) for x in values if x is not None]
    return {'n': len(found), 'missing': len(values)-len(found),
            'mean': statistics.mean(found) if found else None,
            'median': statistics.median(found) if found else None,
            'min': min(found) if found else None, 'max': max(found) if found else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT/dest
    partial = dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    source = json.loads(SOURCE.read_text(encoding='utf8'))
    data = controlled.DATA/'samples.jsonl'
    if source['status'] != 'complete' or source['samples_sha256'] != prior.sha(data):
        raise ValueError('diagnostic/data mismatch')
    rows = prior.read_jsonl(data)
    build.validate_rows(rows)
    rows = [row for row in rows if row['variant'] == 'baseline']
    if len(rows) != 256:
        raise ValueError('unexpected baseline count')
    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model'], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer required')
    annotation = json.loads((prior.ANNOTATIONS/'summary.json').read_text(encoding='utf8'))
    for name, expected in annotation['tokenizer_file_sha256'].items():
        if prior.sha(ROOT/cfg['model']/name) != expected:
            raise ValueError('tokenizer mismatch: '+name)
    checkpoint = prior.SCM/'adapters'/f'token_clip_seed{controlled.SEED}'/'checkpoints'/'step_0512'
    if (source['checkpoint_adapter_sha256'] != prior.sha(checkpoint/'adapter/adapter_model.safetensors')
            or source['checkpoint_optimizer_sha256'] != prior.sha(checkpoint/'optimizer_rng.pt')):
        raise ValueError('checkpoint differs from diagnostic')
    torch.manual_seed(controlled.SEED)
    torch.cuda.manual_seed_all(controlled.SEED)
    torch.set_num_threads(4)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, checkpoint/'adapter', is_trainable=True).eval()
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in named):
        raise ValueError('unexpected trainable parameter basis')
    params = [p for _, p in named]
    results = []
    for index, row in enumerate(rows):
        ids, fractions, coverage, offsets = controlled.token_weights(row, tokenizer)
        losses, target_ids = prior.forward_losses(model, row, tokenizer, cfg)
        if ids != target_ids:
            raise ValueError('target offset ids changed')
        f = fractions['reason']
        masks = {'inclusive': [float(x > 0) for x in f], 'fractional': f}
        if any(x == 1 for x in f):
            masks['strict'] = [float(x == 1) for x in f]
        vectors, info = {}, {}
        for i, (name, mask) in enumerate(masks.items()):
            weights = torch.tensor(mask+[0.0], dtype=losses.dtype, device='cuda')
            loss = (losses*weights).sum()/weights.sum()
            if not bool(torch.isfinite(loss)):
                raise ValueError('non-finite loss')
            vector = prior.diag.vectorize(torch.autograd.grad(loss, params, retain_graph=i+1 < len(masks),
                                                               allow_unused=True), params)
            norm = float(torch.linalg.vector_norm(vector))
            vectors[name] = vector if norm > controlled.ZERO_THRESHOLD else None
            info[name] = {'loss': float(loss.detach()), 'gradient_l2': norm,
                          'near_zero': norm <= controlled.ZERO_THRESHOLD}
        if 'strict' not in masks:
            vectors['strict'] = None
            info['strict'] = {'loss': None, 'gradient_l2': None, 'near_zero': None,
                              'missing_reason': 'no_fully_contained_reason_token'}
        comparisons = {left+'_vs_'+right: controlled.cosine(vectors[left], vectors[right])
                       for left, right in (('strict','inclusive'), ('strict','fractional'), ('fractional','inclusive'))}
        results.append({'sample_id': row['sample_id'], 'group_id': row['group_id'], 'split': row['split'],
                        'operation': row['operation'], 'coverage': coverage['reason'], 'gradients': info,
                        'cosines': comparisons,
                        'overlap_tokens': [x for x in offsets if x['fractions']['reason'] > 0]})
        if (index+1) % 32 == 0:
            print('REASON_BOUNDARY_ROWS', index+1, len(rows), 'seconds', round(time.perf_counter()-started, 1), flush=True)
    with (partial/'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in results:
            out.write(json.dumps(row, ensure_ascii=False)+'\n')
    summaries = {}
    for op in build.OPERATIONS:
        selected = [row for row in results if row['operation'] == op]
        summaries[op] = {'n': len(selected),
            'strict_missing': sum(row['gradients']['strict']['gradient_l2'] is None for row in selected),
            'with_cross_boundary': sum(row['coverage']['cross_boundary_tokens'] > 0 for row in selected),
            'cosines': {key: describe([row['cosines'][key] for row in selected])
                        for key in ('strict_vs_inclusive','strict_vs_fractional','fractional_vs_inclusive')}}
    report = {'status': 'complete', 'post_hoc': True, 'training_seed': controlled.SEED, 'checkpoint_step': 512,
        'source_diagnostic_sha256': prior.sha(SOURCE), 'data_sha256': prior.sha(data),
        'checkpoint_adapter_sha256': prior.sha(checkpoint/'adapter/adapter_model.safetensors'),
        'protocol_sha256': prior.sha(PROTOCOL), 'script_sha256': prior.sha(Path(__file__)),
        'per_sample_sha256': prior.sha(partial/'per_sample.jsonl'), 'by_operation': summaries,
        'elapsed_seconds': time.perf_counter()-started, 'gpu': torch.cuda.get_device_name(0),
        'limitations': ['Post-hoc follow-up after observing the reason-span coverage.',
            'One model, one seed, one checkpoint and related synthetic templates.',
            'Character overlap fraction is a loss-weight heuristic, not token-internal attribution.',
            'No generated quality, independent human review, full training or final test.']}
    (partial/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    if dest.exists():
        raise FileExistsError(dest)
    os.replace(partial, dest)
    print('REASON_BOUNDARY_COMPLETE', dest, prior.sha(dest/'summary.json'), flush=True)


if __name__ == '__main__':
    main()
