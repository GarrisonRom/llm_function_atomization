#!/usr/bin/env python3
"""Compare ordered sequences of saved SFT span gradients to two controls."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/bounded_span_sequence_signal_pilot_v0_1.json'
HELPER = ROOT / 'experiments/10_online_sft_token_gradients/analyze_bounded_span_function_signal_pilot_v0_1.py'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def span_matrix(prefix, cuts):
    result = np.empty((len(cuts) - 1, prefix.shape[1]), dtype=np.float32)
    for i, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        gradient = prefix[right] - prefix[left]
        norm = float(np.linalg.norm(gradient))
        require(np.isfinite(norm) and norm > 0, 'Zero or nonfinite span gradient')
        result[i] = gradient / norm
    return result


def dtw_similarity(matrix):
    """One minus mean cosine distance on a min-cumulative-cost DTW path."""
    values = np.clip(matrix.astype(np.float64, copy=False), -1.0, 1.0)
    n, m = values.shape
    require(n > 0 and m > 0 and np.isfinite(values).all(), 'Invalid span similarity matrix')
    distance = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    lengths = np.zeros((n + 1, m + 1), dtype=np.int64)
    distance[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # Prefer diagonal in exact ties; avoid any label or text input.
            candidates = ((distance[i - 1, j - 1], i - 1, j - 1),
                          (distance[i - 1, j], i - 1, j),
                          (distance[i, j - 1], i, j - 1))
            best, a, b = min(candidates, key=lambda item: item[0])
            distance[i, j] = best + (1.0 - values[i - 1, j - 1])
            lengths[i, j] = lengths[a, b] + 1
    require(np.isfinite(distance[n, m]) and lengths[n, m] > 0, 'DTW path unavailable')
    return float(1.0 - distance[n, m] / lengths[n, m])


def evaluate(pair_scores, rows, operations):
    predictions, same, different = [], [], []
    for i, row in enumerate(rows):
        peers = [j for j, other in enumerate(rows) if i != j and other['step'] == row['step']]
        require(len(peers) == 7, 'Unexpected same-step peer count')
        scores = {}
        for op in operations:
            members = [j for j in peers if rows[j]['operation'] == op]
            require(len(members) == (1 if op == row['operation'] else 2), 'Unexpected class count')
            scores[op] = float(np.mean([pair_scores[min(i, j), max(i, j)] for j in members]))
        ranked = sorted(operations, key=lambda op: (-scores[op], op))
        predictions.append({'sample_id': row['sample_id'], 'step': row['step'], 'operation': row['operation'],
                            'predicted_operation': ranked[0], 'class_scores': scores,
                            'top_two_score_margin': scores[ranked[0]] - scores[ranked[1]],
                            'correct': ranked[0] == row['operation']})
        for j in peers:
            if j <= i:
                continue
            (same if rows[j]['operation'] == row['operation'] else different).append(pair_scores[i, j])
    require(len(same) == 8 and len(different) == 48, 'Unexpected pair inventory')
    return {'correct': sum(x['correct'] for x in predictions), 'total': len(predictions),
            'correct_by_operation': {op: sum(x['correct'] for x in predictions if x['operation'] == op) for op in operations},
            'same_function_pair_count': len(same), 'different_function_pair_count': len(different),
            'mean_same_function_sequence_similarity': float(np.mean(same)),
            'mean_different_function_sequence_similarity': float(np.mean(different)),
            'predictions': predictions}


def distribution(results):
    counts = [result['correct'] for result in results]
    return {'repeats': len(results), 'correct_counts': counts, 'mean_correct': float(np.mean(counts)),
            'min_correct': min(counts), 'max_correct': max(counts),
            'mean_same_function_sequence_similarity': float(np.mean([x['mean_same_function_sequence_similarity'] for x in results])),
            'mean_different_function_sequence_similarity': float(np.mean([x['mean_different_function_sequence_similarity'] for x in results]))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    bounded_cfg_path = ROOT / cfg['bounded_config']
    bounded_cfg = json.loads(bounded_cfg_path.read_text(encoding='utf8'))
    bounded, features, capture, dest = (ROOT / cfg[k] for k in ('bounded_span_dir', 'source_feature_dir', 'capture_dir', 'output_dir'))
    stage = dest.with_name(dest.name + '.partial')
    if dest.exists() or stage.exists():
        raise FileExistsError('Refusing to overwrite output or staging')
    source_summary = json.loads((bounded / 'summary.json').read_text(encoding='utf8'))
    contract = json.loads((features / 'contract.json').read_text(encoding='utf8'))
    require(source_summary['status'] == 'complete' and source_summary['config_sha256'] == sha(bounded_cfg_path), 'Bounded config mismatch')
    require(source_summary['samples_sha256'] == sha(bounded / 'samples.jsonl'), 'Bounded samples hash mismatch')
    require(source_summary['features_inventory_sha256'] == sha(features / 'features.jsonl'), 'Feature inventory hash mismatch')
    require(source_summary['capture_summary_sha256'] == sha(capture / 'summary.json'), 'Capture hash mismatch')
    require(sorted(cfg['analysis_layers']) == sorted(contract['config']['heldout_parameter_layers']) and
            not set(cfg['analysis_layers']) & set(contract['config']['boundary_layers']), 'Invalid analysis layers')
    rows = [json.loads(line) for line in (bounded / 'samples.jsonl').read_text(encoding='utf8').splitlines() if line]
    require(len(rows) == cfg['expected_samples'] == 16 and all(row['status'] == 'segmented' for row in rows), 'Unexpected source inventory')
    require(len({row['sample_id'] for row in rows}) == len(rows), 'Duplicate sample')
    require(Counter((row['step'], row['operation']) for row in rows) == Counter({(step, op): 2 for step in (1, 2) for op in cfg['operations']}),
            'Expected two examples per operation per training step')
    spec = importlib.util.spec_from_file_location('pooled_span_signal', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    ranges = helper.coordinate_ranges(capture / 'parameter_coordinates.json', cfg['analysis_layers'], cfg['expected_recorded_coordinates'])
    size = sum(end - start for start, end in ranges)
    variants = [[] for _ in range(cfg['random_partitions_per_sample'] + 1)]
    orders = [[] for _ in range(cfg['random_partitions_per_sample'])]
    started = time.monotonic()
    for sample in rows:
        directory = capture / 'sequences' / f"step_{sample['step']:04d}_seq_{sample['sequence_in_batch']:02d}"
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf8'))
        require(meta['status'] == 'complete_sequence' and meta['sample_id'] == sample['sample_id'], 'Capture sample mismatch')
        raw = np.load(directory / 'token_gradients.npy', mmap_mode='r', allow_pickle=False)
        n = sample['non_eos_tokens']
        require(list(raw.shape) == meta['gradient_shape'] and raw.dtype == np.float32 and
                raw.shape == (n + 1, cfg['expected_recorded_coordinates']), 'Unexpected raw gradient shape')
        with np.load(features / 'features' / sample['feature_file'], allow_pickle=False) as f:
            norms = f['norm_boundary']
        require(len(norms) == n and np.isfinite(norms).all(), 'Boundary norms mismatch')
        floor = max(bounded_cfg['absolute_gradient_norm_floor'], bounded_cfg['relative_gradient_norm_floor'] * float(np.max(norms)))
        mask = norms >= floor
        cuts = sample['cuts_in_original_token_positions']
        require(cuts[0] == 0 and cuts[-1] == n, 'Source cuts do not cover sample')
        random, _ = helper.random_cuts(cuts, mask, cfg, bounded_cfg, sample['sample_id'])
        prefix = np.empty((n + 1, size), dtype=np.float64)
        prefix[0] = 0
        offset = 0
        for left, right in ranges:
            width = right - left
            prefix[1:, offset:offset + width] = raw[:n, left:right]
            offset += width
        np.cumsum(prefix[1:], axis=0, dtype=np.float64, out=prefix[1:])
        for k, candidate in enumerate([cuts] + random):
            variants[k].append(span_matrix(prefix, candidate))
        seed = hashlib.sha256((cfg['random_seed'] + '|span-order|' + sample['sample_id']).encode('utf8')).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
        for k in range(cfg['random_partitions_per_sample']):
            if len(cuts) - 1 <= 1:
                raise ValueError('A single span cannot be order-shuffled')
            order = rng.permutation(len(cuts) - 1)
            while np.array_equal(order, np.arange(len(order))):
                order = rng.permutation(len(order))
            orders[k].append(order)
        del prefix, raw
        print('SPAN_SEQUENCE_PROGRESS', json.dumps({'completed_samples': len(variants[0]), 'total_samples': len(rows),
              'elapsed_seconds': round(time.monotonic() - started, 1)}), flush=True)
    pairs = [(i, j) for i, x in enumerate(rows) for j in range(i + 1, len(rows)) if x['step'] == rows[j]['step']]
    require(len(pairs) == 56, 'Unexpected same-step pair count')
    base_cosines = {(i, j): variants[0][i] @ variants[0][j].T for i, j in pairs}
    base = evaluate({pair: dtw_similarity(matrix) for pair, matrix in base_cosines.items()}, rows, cfg['operations'])
    shuffled = []
    for order in orders:
        scores = {(i, j): dtw_similarity(base_cosines[i, j][np.ix_(order[i], order[j])]) for i, j in pairs}
        shuffled.append(evaluate(scores, rows, cfg['operations']))
    random_results = []
    for k in range(1, len(variants)):
        scores = {(i, j): dtw_similarity(variants[k][i] @ variants[k][j].T) for i, j in pairs}
        random_results.append(evaluate(scores, rows, cfg['operations']))
        print('SPAN_SEQUENCE_CONTROL', json.dumps({'completed_random_repeats': k,
              'total_random_repeats': len(variants) - 1, 'elapsed_seconds': round(time.monotonic() - started, 1)}), flush=True)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)), 'helper_sha256': sha(HELPER),
              'bounded_samples_sha256': sha(bounded / 'samples.jsonl'),
              'analysis_parameter_coordinates': size, 'samples': len(rows), 'source_trajectory_steps': 2,
              'bounded_ordered': {k:v for k,v in base.items() if k != 'predictions'},
              'random_boundaries': distribution(random_results), 'shuffled_span_order': distribution(shuffled),
              'elapsed_seconds': round(time.monotonic() - started, 2), 'notes': cfg['notes']}
    stage.mkdir(parents=True)
    with (stage / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for condition, observation in ([('bounded_ordered', base)] +
              [(f'random_boundary_{i:02d}', x) for i, x in enumerate(random_results, start=1)] +
              [(f'shuffled_order_{i:02d}', x) for i, x in enumerate(shuffled, start=1)]):
            for prediction in observation['predictions']:
                out.write(json.dumps({'condition': condition, **prediction}, ensure_ascii=False, allow_nan=False) + '\n')
    result['predictions_sha256'] = sha(stage / 'predictions.jsonl')
    (stage / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    stage.rename(dest)
    print('SPAN_SEQUENCE_SIGNAL_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
