#!/usr/bin/env python3
"""Describe saved live-SFT token gradients without modifying the training run.

This is exploratory signal-quality and parameter-location analysis, not a
functional-span detector or an evaluation of model behaviour. It reads only
completed samples and preserves one record per original token. Norms are
computed in float64; the source vectors are the saved float32 arrays.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer


ROOT = Path.cwd()
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/online_sft_token_gradients_v0_1'


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    return {key: float(value) for key, value in zip(
        ('min', 'median', 'p90', 'max'),
        (np.min(values), np.median(values), np.quantile(values, .9), np.max(values)))}


def inspect_sequence(path, coordinates, tokenizer):
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
    if meta.get('status') != 'complete_sequence':
        return None
    vectors = np.load(path / 'token_gradients.npy', mmap_mode='r')
    losses = np.load(path / 'token_losses.npy', mmap_mode='r')
    ids = meta['target_token_ids']
    if (list(vectors.shape) != meta['gradient_shape'] or
            vectors.shape[0] != len(ids) or len(ids) != len(losses)):
        raise ValueError('Inconsistent completed data: ' + str(path))

    count = len(ids)
    norm_sq = np.zeros(count, dtype=np.float64)
    prev_dot = np.full(count, np.nan, dtype=np.float64)
    block_energy = defaultdict(float)
    previous = None
    # A small block avoids copying the complete memory-mapped array.
    for start in range(0, count, 8):
        end = min(start + 8, count)
        block = np.asarray(vectors[start:end], dtype=np.float64)
        norm_sq[start:end] = np.einsum('ij,ij->i', block, block)
        if previous is not None:
            prev_dot[start] = np.dot(previous, block[0])
        if len(block) > 1:
            prev_dot[start + 1:end] = np.einsum('ij,ij->i', block[1:], block[:-1])
        for coord in coordinates:
            x = block[:, coord['start']:coord['end']]
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', coord['name'])
            if not match:
                raise ValueError('Unknown parameter name: ' + coord['name'])
            key = ('layer_' + match.group(1), match.group(2), match.group(3))
            block_energy[key] += float(np.einsum('ij,ij->', x, x))
        previous = block[-1].copy()

    norms = np.sqrt(norm_sq)
    max_norm = float(norms.max(initial=0.0))
    # A heuristic screening flag only: it is not a statistical uncertainty estimate.
    norm_floor = max(1e-12, max_norm * 1e-5)
    usable = norms >= norm_floor
    cosine = np.full(count, np.nan, dtype=np.float64)
    if count > 1:
        valid = usable[1:] & usable[:-1]
        numerator = prev_dot[1:][valid]
        cosine[1:][valid] = np.clip(numerator / (norms[1:][valid] * norms[:-1][valid]), -1.0, 1.0)
    total_energy = sum(block_energy.values())
    layers = defaultdict(float)
    factors = defaultdict(float)
    for (layer, module, factor), value in block_energy.items():
        layers[layer] += value
        factors[factor] += value
    layer_share = {key: val / total_energy for key, val in sorted(layers.items())} if total_energy else {}
    factor_share = {key: val / total_energy for key, val in sorted(factors.items())} if total_energy else {}
    common = {key: meta.get(key) for key in (
        'step', 'sequence_in_batch', 'operation', 'task_family', 'language',
        'sample_id', 'pair_id', 'target_tokens', 'gradient_file_bytes',
        'gradient_reconstruction_relative_error', 'gradient_reconstruction_cosine')}
    common.update({
        'target_text': tokenizer.decode(ids, skip_special_tokens=False),
        'token_loss_stats': stats(losses), 'gradient_norm_stats': stats(norms),
        'exact_zero_norm_tokens': int(np.count_nonzero(norms == 0.0)),
        'small_norm_lt_1e_minus_6_tokens': int(np.count_nonzero(norms < 1e-6)),
        'heuristic_direction_floor': norm_floor,
        'below_direction_floor_tokens': int(np.count_nonzero(~usable)),
        'adjacent_cosine_stats_above_floor': stats(cosine[np.isfinite(cosine)]),
        'adjacent_pairs_above_floor': int(np.isfinite(cosine).sum()),
        'layer_gradient_squared_norm_share': layer_share,
        'lora_factor_gradient_squared_norm_share': factor_share,
    })
    tokens = []
    for index, token_id in enumerate(ids):
        tokens.append({
            'step': meta['step'], 'sequence_in_batch': meta['sequence_in_batch'],
            'sample_id': meta['sample_id'], 'token_index': index, 'token_id': token_id,
            'token_piece': tokenizer.convert_ids_to_tokens(int(token_id)),
            'loss': float(losses[index]), 'gradient_l2': float(norms[index]),
            'direction_above_heuristic_floor': bool(usable[index]),
            'cosine_to_previous': float(cosine[index]) if np.isfinite(cosine[index]) else None,
        })
    return common, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first-steps', type=int, default=2,
                        help='Analyze completed samples up to this step; 0 means all completed steps.')
    parser.add_argument('--label', default='first_two_steps',
                        help='Output subdirectory name for this analysis snapshot.')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.label):
        raise ValueError('Invalid output label')
    dest = RUN / 'analysis' / args.label
    dest.mkdir(parents=True, exist_ok=False)
    coords = json.loads((RUN / 'parameter_coordinates.json').read_text(encoding='utf8'))['coordinates']
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/base/qwen3_1_7b', local_files_only=True)
    samples = []
    with (dest / 'token_records.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for meta_path in sorted((RUN / 'sequences').glob('*/metadata.json')):
            meta = json.loads(meta_path.read_text(encoding='utf8'))
            if meta.get('status') != 'complete_sequence':
                continue
            if args.first_steps and meta['step'] > args.first_steps:
                continue
            result = inspect_sequence(meta_path.parent, coords, tokenizer)
            if result is None:
                continue
            sample, tokens = result
            samples.append(sample)
            for token in tokens:
                out.write(json.dumps(token, ensure_ascii=False, allow_nan=False) + '\n')
            print('ANALYZED', sample['step'], sample['sequence_in_batch'],
                  sample['operation'], sample['target_tokens'], flush=True)
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'sample_count': len(samples),
        'token_count': sum(item['target_tokens'] for item in samples),
        'sample_counts_by_operation': dict(Counter(item['operation'] for item in samples)),
        'note': 'Exploratory description of recorded LoRA gradients, not confirmed functional structure. The norm floor is heuristic.',
        'samples': samples,
    }
    (dest / 'sample_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print('RESULT', json.dumps({'sample_count': report['sample_count'], 'token_count': report['token_count'],
                                'path': str(dest)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
