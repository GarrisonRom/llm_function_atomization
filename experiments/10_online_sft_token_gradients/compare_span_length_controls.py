#!/usr/bin/env python3
"""Compare found spans with shuffled lengths on fixed held-out layer coordinates."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from discover_gradient_spans import prepare, score, task_rng, write_json


ROOT = Path.cwd()
cfg = json.loads((ROOT / 'configs/training/gradient_span_discovery_v0_1.json').read_text(encoding='utf8'))
base = ROOT / cfg['output_directory']
out = base / 'segmentation'
samples = [json.loads(line) for line in (out / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
if len(samples) != 400:
    raise ValueError('Expected exactly 400 segmentation records')
results = []
for row in samples:
    common = {key: row[key] for key in ('step', 'sequence_in_batch', 'pair_id', 'sample_id', 'operation',
                                        'task_family', 'language', 'split', 'total_tokens', 'status')}
    if row['status'] != 'eligible' or row['segments'] < 2:
        results.append({**common, 'control_status': 'no_multiple_segments'})
        continue
    with np.load(base / 'features' / row['feature_file']) as archive:
        data = {key: archive[key] for key in archive.files}
    prepared = prepare(row, data, cfg['relative_norm_floor'], cfg['absolute_norm_floor'])
    proposed = row['cuts']
    proposed_cohesion, proposed_pairs = score(prepared['validation'], prepared['validation_available'], proposed)
    output = {**common, 'segments': row['segments'], 'proposed_cohesion': proposed_cohesion,
              'proposed_validation_token_pairs': proposed_pairs, 'control_status': 'multiple_segments'}
    for mode in ('same_reliable_token_lengths', 'same_output_token_lengths'):
        if mode == 'same_reliable_token_lengths':
            lengths = np.diff(proposed).astype(int)
        else:
            lengths = np.asarray([s['token_length'] for s in row['spans']], dtype=int)
        rng = task_rng(cfg['random_seed'], row['sample_id'], mode)
        controls, seen = [], set()
        for _ in range(64):
            shuffled = rng.permutation(lengths)
            if np.array_equal(shuffled, lengths):
                continue
            boundaries = np.cumsum(shuffled)[:-1]
            if mode == 'same_reliable_token_lengths':
                cuts = [0] + [int(v) for v in boundaries] + [len(prepared['positions'])]
            else:
                cuts = [0] + [int(np.searchsorted(prepared['positions'], v, side='left')) for v in boundaries] + [len(prepared['positions'])]
            key = tuple(cuts)
            if key in seen:
                continue
            seen.add(key)
            value, pairs = score(prepared['validation'], prepared['validation_available'], cuts)
            if value is not None:
                controls.append(value)
            if len(controls) >= cfg['random_control_repeats']:
                break
        output[mode] = {'valid_distinct_permutations': len(controls),
                        'control_mean': float(np.mean(controls)) if controls else None,
                        'gain': float(proposed_cohesion - np.mean(controls)) if controls else None}
    results.append(output)


def group_summary(rows, mode):
    grouped = {}
    for row in rows:
        value = row.get(mode, {}).get('gain')
        if value is not None:
            grouped.setdefault(row['pair_id'], []).append(value)
    values = [float(np.mean(v)) for v in grouped.values()]
    return {'sequences': sum(row.get(mode, {}).get('gain') is not None for row in rows),
            'materials': len(values), 'mean_gain': float(np.mean(values)) if values else None,
            'median_gain': float(np.median(values)) if values else None,
            'positive_materials': sum(x > 0 for x in values)}


report = {'created_utc': datetime.now(timezone.utc).isoformat(),
          'control_description': 'Shuffle the order of the discovered lengths without changing their multiset; compare mean held-out-layer cosine. Zero-change shuffles are excluded.',
          'summary': {split + '/' + mode: group_summary([r for r in results if r['split'] == split], mode)
                      for split in ('discovery', 'heldout')
                      for mode in ('same_reliable_token_lengths', 'same_output_token_lengths')},
          'notes': ['Only samples with at least two unequal segment lengths can have a nontrivial shuffled-length comparison.',
                    'The held-out material groups were part of the original SFT trajectory.',
                    'Mean cosine is not task correctness or evidence of a causal reasoning circuit.']}
with (out / 'length_control_records.jsonl').open('x', encoding='utf8', newline='\n') as stream:
    for row in results:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
write_json(out / 'length_control_summary.json', report)
print('LENGTH_CONTROLS_COMPLETE', json.dumps(report['summary'], ensure_ascii=False), flush=True)
