#!/usr/bin/env python3
"""Calibrate global/per-layer LoRA sketches and summarize development matrices."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('whole', 'span')
LAYERS = 28


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def calibration(exact, sketch):
    valid = np.isfinite(exact).all(axis=1) & np.isfinite(sketch).all(axis=1)
    en, sn = np.linalg.norm(exact, axis=1), np.linalg.norm(sketch, axis=1)
    valid &= (en > 1e-20) & (sn > 1e-20)
    if int(valid.sum()) < 4:
        return {'status': 'insufficient_nonzero_anchors', 'anchor_vectors': int(valid.sum()), 'pairs': 0}
    exact = exact[valid] / en[valid, None]
    sketch = sketch[valid] / sn[valid, None]
    n = len(exact)
    errors = np.abs(exact @ exact.T - sketch @ sketch.T)[np.triu_indices(n, 1)]
    p95 = float(np.quantile(errors, .95))
    return {'status': 'p95_at_most_0.05' if p95 <= .05 else 'p95_exceeds_0.05',
            'anchor_vectors': n, 'pairs': len(errors), 'absolute_cosine_error_p95': p95,
            'absolute_cosine_error_max': float(errors.max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.checkpoint not in [x['name'] for x in cfg['checkpoints']]:
        raise ValueError('unknown checkpoint')
    root = ROOT / cfg['output_directory']
    result = json.loads((root / 'result.json').read_text(encoding='utf8'))
    if result['status'] != 'complete_unreviewed_neuron_channel_observation':
        raise ValueError('observation not complete')
    paths = sorted((root / 'shards' / args.checkpoint).glob('*.npz'))
    anchors = sorted((root / 'anchors' / args.checkpoint).glob('*.npz'))
    if len(paths) != result['groups_per_checkpoint'] or len(anchors) != 10:
        raise ValueError('unexpected shard or anchor count')
    coordinates = json.loads((root / ('parameter_coordinates_' + args.checkpoint + '.json')).read_text(encoding='utf8'))
    indices, offset = [[] for _ in range(LAYERS)], 0
    for item in coordinates:
        end = offset + item['elements']
        indices[item['layer']].append((offset, end))
        offset = end
    if any(not item for item in indices):
        raise ValueError('a layer has no coordinates')
    pool = {mode: {'exact': [], 'global': [], 'layers': []} for mode in MODES}
    for anchor_path in anchors:
        probe_path = root / 'shards' / args.checkpoint / anchor_path.name
        with np.load(anchor_path, allow_pickle=False) as anchor, np.load(probe_path, allow_pickle=False) as probe:
            if anchor['metadata'].tobytes() != probe['metadata'].tobytes():
                raise ValueError('anchor metadata mismatch')
            for mode in MODES:
                pool[mode]['exact'].append(anchor[mode + '_lora'].copy())
                pool[mode]['global'].append(probe[mode + '_global_sketch'].copy())
                pool[mode]['layers'].append(probe[mode + '_layer_sketch'].copy())
    calibrations = {}
    for mode in MODES:
        exact = np.concatenate(pool[mode]['exact'], axis=0)
        global_ = np.concatenate(pool[mode]['global'], axis=0)
        layer_ = np.concatenate(pool[mode]['layers'], axis=0)
        if exact.shape[1] != offset:
            raise ValueError('anchor coordinate length mismatch')
        values = {'global': calibration(exact, global_), 'layers': []}
        for layer in range(LAYERS):
            vector = np.concatenate([exact[:, start:end] for start, end in indices[layer]], axis=1)
            values['layers'].append(calibration(vector, layer_[:, layer, :]))
        calibrations[mode] = values
        del exact, global_, layer_
    # Avoid retaining the large exact anchor pool while scanning all shards.
    del pool
    matrices = defaultdict(lambda: np.zeros((LAYERS, 4, 4), dtype=np.float64))
    global_matrices = defaultdict(lambda: np.zeros((4, 4), dtype=np.float64))
    counts, global_counts = Counter(), Counter()
    qv_sums, qv_counts = defaultdict(lambda: np.zeros((4, LAYERS, 2), dtype=np.float64)), Counter()
    missing = Counter()
    for number, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as ar:
            meta = json.loads(ar['metadata'].tobytes().decode('utf8'))
            if len(meta) != 4 or tuple(x['operation'] for x in meta) != OPS:
                raise ValueError('misordered operations')
            split, family = meta[0]['split'], meta[0]['task_family']
            for mode in MODES:
                qv = ar[mode + '_qv_norm_sq']
                if not np.isfinite(qv).all():
                    missing[(split, family, mode)] += 1
                    continue
                total = qv.sum(axis=(1, 2), keepdims=True)
                if np.any(total <= 1e-30):
                    missing[(split, family, mode)] += 1
                    continue
                key = (split, family, mode)
                qv_sums[key] += qv / total
                qv_counts[key] += 1
                if split != 'candidate_validation':
                    continue
                global_sketch = ar[mode + '_global_sketch']
                norms = np.linalg.norm(global_sketch, axis=1)
                if np.all(norms > 1e-20) and calibrations[mode]['global']['status'] == 'p95_at_most_0.05':
                    unit = global_sketch / norms[:, None]
                    global_matrices[key] += unit @ unit.T
                    global_counts[key] += 1
                layer_sketch = ar[mode + '_layer_sketch']
                norms = np.linalg.norm(layer_sketch, axis=2)
                unit = np.divide(layer_sketch, norms[:, :, None], out=np.zeros_like(layer_sketch),
                                 where=norms[:, :, None] > 1e-20)
                for layer in range(LAYERS):
                    if (np.all(norms[:, layer] > 1e-20)
                            and calibrations[mode]['layers'][layer]['status'] == 'p95_at_most_0.05'):
                        matrices[key][layer] += unit[:, layer, :] @ unit[:, layer, :].T
                        counts[(*key, layer)] += 1
        if number % 500 == 0:
            print('LORA_ANALYSIS_PROGRESS', number, '/', len(paths), flush=True)
    summaries = []
    for key in sorted(qv_sums):
        split, family, mode = key
        layers = []
        for layer in range(LAYERS):
            n = counts[(*key, layer)]
            layers.append({'layer': layer, 'n': n, 'cosine': (matrices[key][layer] / n).tolist() if n else None})
        gn = global_counts[key]
        summaries.append({'split': split, 'family': family, 'mode': mode, 'n_qv': qv_counts[key],
                          'mean_qv_squared_gradient_fraction_by_operation_layer': (qv_sums[key] / qv_counts[key]).tolist(),
                          'global_cosine_n': gn,
                          'global_cosine': (global_matrices[key] / gn).tolist() if gn else None,
                          'layers': layers})
    dest = root / 'analysis' / ('lora_' + args.checkpoint + '_final')
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory', 'checkpoint': args.checkpoint,
              'groups': len(paths), 'anchor_groups': len(anchors), 'operations': list(OPS),
              'sketch_calibration': calibrations, 'summaries': summaries,
              'missing_groups': {str(key): val for key, val in missing.items()},
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'source_provenance_sha256': sha(root / 'provenance.json'),
              'limitations': cfg['limitations'] + ['Only ten anchor material groups per state; their pairs are not independent.',
                  'A passing p95 calibration is not a guarantee for each comparison.',
                  'Per-layer matrices are omitted when calibration does not meet the 0.05 p95 threshold.',
                  'Q/V gradient fractions are parameterization dependent and are not learned ability or actual optimizer updates.'],
              'updated_utc': datetime.now(timezone.utc).isoformat()}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('LORA_ANALYSIS_COMPLETE', str(dest), flush=True)


if __name__ == '__main__':
    main()
