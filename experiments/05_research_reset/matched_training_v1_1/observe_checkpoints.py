#!/usr/bin/env python3
"""Recompute sample and output-role gradients at saved SFT checkpoints.

These are eval-mode diagnostics, not the stochastic gradients used by AdamW.
Selection is deterministic by material, aligned across the four operations.
Only the frozen training/development candidates are read.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1'))
import observe

CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
SELECTION = 'matched-dynamic-probes-2026-11-18-v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(split, pair_id):
    return hashlib.sha256('|'.join((SELECTION, split, pair_id)).encode('utf8')).digest()


def read(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', choices=OPS, required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op = args.operation
    data = ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    train_path, dev_path = data / f'train_{op}.jsonl.gz', data / 'development_both_views.jsonl.gz'
    for path in (train_path, dev_path):
        if sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('frozen candidate digest mismatch')
    train = list(read(train_path))
    dev = [row for row in read(dev_path) if row['operation'] == op and 'original_sample_id' not in row]
    selected = []
    for split, rows, count in (('candidate_train', train, 20), ('candidate_validation', dev, 10)):
        families = defaultdict(list)
        for row in rows:
            if row['split'] != split or row['operation'] != op:
                raise ValueError('wrong sample provenance')
            families[row['task_family']].append(row)
        if len(families) != 5:
            raise ValueError('unexpected family count')
        for family, pool in sorted(families.items()):
            group = sorted(pool, key=lambda r: rank(split, r['pair_id']))[:count]
            if len(group) != count or len({r['pair_id'] for r in group}) != count:
                raise ValueError('insufficient distinct probe groups')
            selected.extend(group)
    if len(selected) != 150:
        raise ValueError('unexpected probe count')
    training = ROOT / cfg['output_directory'] / op
    result_path = training / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf8'))
    if result['status'] != 'complete' or result['config_sha256'] != sha(CONFIG):
        raise ValueError('training not complete or configuration changed')
    stages = [0, result['optimizer_steps'] // 2, result['optimizer_steps']]
    paths = [training / 'checkpoints' / f'step_{step:04d}' / 'adapter' for step in stages]
    if any(not (path / 'adapter_model.safetensors').is_file() for path in paths):
        raise ValueError('missing checkpoint adapter')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    dest = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    shard_dir = dest / 'shards'
    shard_dir.mkdir()
    provenance = {'operation': op, 'selection': SELECTION, 'samples': len(selected), 'steps': stages,
                  'train_sha256': sha(train_path), 'development_sha256': sha(dev_path),
                  'training_result_sha256': sha(result_path), 'config_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)),
                  'observer_sha256': sha(Path(observe.__file__)),
                  'checkpoint_adapter_sha256': {str(step): sha(path / 'adapter_model.safetensors')
                                                for step, path in zip(stages, paths, strict=True)},
                  'selected_samples': [{'sample_id': r['sample_id'], 'pair_id': r['pair_id'],
                                        'split': r['split'], 'family': r['task_family']} for r in selected]}
    (dest / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    started = time.monotonic()
    try:
        base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        counts, coordinate_reference = Counter(), None
        for step, adapter in zip(stages, paths, strict=True):
            model = PeftModel.from_pretrained(base, adapter, is_trainable=True).eval()
            named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            coordinates = [{'name': name, 'shape': list(p.shape), 'elements': p.numel()} for name, p in named]
            if coordinates != json.loads((training / 'parameter_coordinates.json').read_text(encoding='utf8')):
                raise ValueError('training and diagnostic parameter coordinates differ')
            if coordinate_reference is not None and coordinates != coordinate_reference:
                raise ValueError('checkpoint coordinate mismatch')
            coordinate_reference = coordinates
            params = [p for _, p in named]
            size, dim = sum(p.numel() for p in params), cfg['gradient_sketch_dimensions']
            generator = torch.Generator(device='cuda').manual_seed(cfg['gradient_sketch_seed'])
            buckets = torch.randint(dim, (size,), generator=generator, dtype=torch.int64, device='cuda')
            signs = torch.randint(2, (size,), generator=generator, dtype=torch.int8, device='cuda').float().mul_(2).sub_(1)
            strata = Counter()
            for row in selected:
                key = (row['split'], row['task_family'])
                # One full and role anchor per family/split/stage.
                exact = strata[key] == 0
                strata[key] += 1
                meta, full, roles, full_anchor, role_anchor = observe.observe_one(
                    model, params, row, buckets, signs, dim, exact, exact)
                filename = f"{step:04d}_" + hashlib.sha256(row['sample_id'].encode('utf8')).hexdigest() + '.npz'
                path = shard_dir / filename
                temporary = path.with_name(path.name + '.partial')
                with temporary.open('xb') as stream:
                    np.savez_compressed(stream, metadata=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf8'), dtype=np.uint8),
                        full_sketch=full, role_sketches=np.stack(roles),
                        exact_full=full_anchor if full_anchor is not None else np.empty((0,), dtype=np.float32),
                        exact_role=role_anchor if role_anchor is not None else np.empty((0,), dtype=np.float32))
                os.replace(temporary, path)
                counts[str(step)] += 1
                if counts[str(step)] % 25 == 0:
                    print('DYNAMIC_PROBE_PROGRESS', op, step, counts[str(step)], '/', len(selected), flush=True)
            base = model.unload()
            del model, params, buckets, signs
            torch.cuda.empty_cache()
        if any(counts[str(step)] != len(selected) for step in stages):
            raise ValueError('incomplete dynamic probes')
        result = {'status': 'complete_unreviewed_dynamic_probes', 'operation': op, 'steps': stages,
                  'samples_per_step': len(selected), 'records': sum(counts.values()), 'stage_counts': dict(counts),
                  'provenance_sha256': sha(dest / 'provenance.json'),
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'limitations': ['Eval mode recomputation is not the stochastic training update.',
                      'Four independent adapters have diverging parameter states.',
                      'Automatic span roles and references are not fully human-reviewed.',
                      'Exact anchors are limited; calibrate before interpreting sketch cosines.',
                      'No final-test records are used.']}
        (dest / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('DYNAMIC_PROBE_COMPLETE', op, json.dumps({'records': result['records'], 'seconds': result['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
