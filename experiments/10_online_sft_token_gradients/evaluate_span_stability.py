#!/usr/bin/env python3
"""Measure exploratory boundary stability under layer and signal-floor changes."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from discover_gradient_spans import partition, prepare, random_partition, task_rng, write_json


ROOT = Path.cwd()
cfg = json.loads((ROOT / 'configs/training/gradient_span_discovery_v0_1.json').read_text(encoding='utf8'))
base = ROOT / cfg['output_directory']
seg = base / 'segmentation'
summary = json.loads((seg / 'summary.json').read_text(encoding='utf8'))
penalty = summary['selected_penalty']
rows = [json.loads(line) for line in (seg / 'samples.jsonl').read_text(encoding='utf8').splitlines()]


def boundaries(positions, cuts):
    return [int((int(positions[c - 1]) + 1 + int(positions[c])) // 2) for c in cuts[1:-1]]


def f1(a, b, tolerance):
    a, b = sorted(a), sorted(b)
    if not a and not b:
        return None
    i = j = matches = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            matches += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return 2 * matches / (len(a) + len(b))


records = []
for row in rows:
    if row['status'] != 'eligible' or row['segments'] < 2:
        continue
    with np.load(base / 'features' / row['feature_file']) as archive:
        data = {key: archive[key] for key in archive.files}
    primary = [s['token_end_exclusive'] for s in row['spans'][:-1]]
    gaps = [s['boundary_after_uncertainty']['uncertain_gap_tokens'] for s in row['spans'][:-1]]
    result = {key: row[key] for key in ('step', 'sequence_in_batch', 'pair_id', 'sample_id', 'operation', 'split', 'task_family', 'language')}
    result.update({'primary_boundary_count': len(primary), 'uncertainty_gaps': gaps})
    for name, relative, reverse in (
        ('reversed_layers', cfg['relative_norm_floor'], True),
        ('smaller_norm_floor', cfg['sensitivity_relative_norm_floor'], False)):
        alt = prepare(row, data, relative, cfg['absolute_norm_floor'], reverse=reverse)
        n = len(alt['positions'])
        minimum = cfg['minimum_reliable_tokens_per_segment']
        if n < 2 * minimum:
            result[name] = {'status': 'insufficient_signal'}
            continue
        cuts = partition(alt['train'], penalty, minimum)
        found = boundaries(alt['positions'], cuts)
        rng = task_rng(cfg['random_seed'], row['sample_id'], 'boundary_stability_' + name)
        controls = []
        for _ in range(cfg['random_control_repeats']):
            rand = random_partition(n, len(cuts) - 1, minimum, rng)
            controls.append(boundaries(alt['positions'], rand))
        metrics = {}
        for tolerance in (0, 2, 5):
            value = f1(primary, found, tolerance)
            baselines = [f1(primary, c, tolerance) for c in controls]
            baselines = [x for x in baselines if x is not None]
            metrics[str(tolerance)] = {'f1': value, 'random_count_matched_f1': float(np.mean(baselines)) if baselines else None}
        result[name] = {'status': 'eligible', 'alternative_boundary_count': len(found),
                        'metrics_by_token_tolerance': metrics}
    records.append(result)


def aggregate(items, scenario, tolerance):
    groups = defaultdict(list)
    baseline = defaultdict(list)
    included = 0
    for row in items:
        s = row[scenario]
        if s['status'] != 'eligible':
            continue
        value = s['metrics_by_token_tolerance'][str(tolerance)]['f1']
        random_value = s['metrics_by_token_tolerance'][str(tolerance)]['random_count_matched_f1']
        if value is not None and random_value is not None:
            groups[row['pair_id']].append(value)
            baseline[row['pair_id']].append(random_value)
            included += 1
    means = [float(np.mean(v)) for v in groups.values()]
    controls = [float(np.mean(baseline[k])) for k in groups]
    return {'sequences': included, 'materials': len(means),
            'material_mean_f1': float(np.mean(means)) if means else None,
            'material_mean_random_f1': float(np.mean(controls)) if controls else None,
            'material_mean_f1_gain': float(np.mean(np.asarray(means) - np.asarray(controls))) if means else None}


report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'selected_penalty': penalty,
          'description': 'One-to-one boundary F1 at stated token tolerance. Controls randomly place the same number of boundaries among reliable-token positions.',
          'summaries': {split + '/' + name + '/tolerance_' + str(tol): aggregate([r for r in records if r['split'] == split], name, tol)
                        for split in ('discovery', 'heldout') for name in ('reversed_layers', 'smaller_norm_floor') for tol in (0, 2, 5)},
          'boundary_uncertainty': {},
          'limitations': ['Sensitivity settings use the penalty selected for the primary setting.',
                          'Nominal boundaries inside low-signal gaps are only midpoints, not measured exact boundaries.',
                          'The holdout was used in the original SFT trajectory and is not an independent model test.']}
for split in ('discovery', 'heldout'):
    rr = [r for r in records if r['split'] == split]
    gaps = [g for row in rr for g in row['uncertainty_gaps']]
    report['boundary_uncertainty'][split] = {'sequences': len(rr), 'boundaries': len(gaps),
        'gap_at_least_one_token': sum(g >= 1 for g in gaps),
        'gap_at_least_four_tokens': sum(g >= 4 for g in gaps),
        'gap_at_least_ten_tokens': sum(g >= 10 for g in gaps),
        'max_gap_tokens': max(gaps, default=0)}
with (seg / 'boundary_stability_records.jsonl').open('x', encoding='utf8', newline='\n') as stream:
    for row in records:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
write_json(seg / 'boundary_stability_summary.json', report)
print('BOUNDARY_STABILITY_COMPLETE', json.dumps({'heldout_reversed_2': report['summaries']['heldout/reversed_layers/tolerance_2'],
      'heldout_floor_2': report['summaries']['heldout/smaller_norm_floor/tolerance_2'],
      'heldout_uncertainty': report['boundary_uncertainty']['heldout']}, ensure_ascii=False), flush=True)
