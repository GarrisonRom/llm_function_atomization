#!/usr/bin/env python3
"""Compare bounded SFT-span gradient similarities with random boundaries.

Uses saved token gradients only, in the parameter layers not used for boundary
selection. Function labels are used only for a supervised, same-step diagnostic
after segmentation. No model is loaded, trained, or evaluated for task quality.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/bounded_span_function_signal_pilot_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coordinate_ranges(path, layers, expected):
    info = json.loads(path.read_text(encoding='utf8'))
    require(info['selected_count'] == expected, 'Recorded coordinate count mismatch')
    result, found = [], set()
    for coord in info['coordinates']:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.', coord['name'])
        require(match is not None, 'Unrecognized parameter coordinate')
        layer = int(match.group(1))
        if layer in layers:
            require(0 <= coord['start'] < coord['end'] <= expected, 'Invalid coordinate bounds')
            result.append((coord['start'], coord['end']))
            found.add(layer)
    require(found == set(layers) and result, 'Analysis layers are missing')
    require(all(result[i][1] <= result[i + 1][0] for i in range(len(result) - 1)), 'Overlapping coordinates')
    return result


def random_cuts(cuts, mask, cfg, bounded_cfg, sample_id):
    lengths = np.diff(cuts)
    require(np.all((lengths >= bounded_cfg['min_tokens_inclusive']) &
                   (lengths <= bounded_cfg['max_tokens_inclusive'])), 'Source cut lengths are out of bounds')
    seed = hashlib.sha256((cfg['random_seed'] + '|' + sample_id).encode('utf8')).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
    signal_prefix = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    output, seen, draws = [], {tuple(cuts)}, 0
    while len(output) < cfg['random_partitions_per_sample'] and draws < cfg['max_random_draws_per_sample']:
        draws += 1
        candidate = [0] + np.cumsum(rng.permutation(lengths)).astype(int).tolist()
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        if np.any(np.diff(signal_prefix[candidate]) < bounded_cfg['minimum_reliable_gradient_tokens_per_span']):
            continue
        require(candidate[-1] == len(mask), 'Random control does not cover the sample')
        output.append(candidate)
    require(len(output) == cfg['random_partitions_per_sample'], 'Insufficient distinct valid random boundaries')
    return output, draws


def span_prototype(prefix, cuts):
    """Mean of unit span-gradient vectors, keeping parameter coordinates."""
    result = np.zeros(prefix.shape[1], dtype=np.float64)
    norms = []
    for left, right in zip(cuts[:-1], cuts[1:]):
        gradient = prefix[right] - prefix[left]
        norm = float(np.linalg.norm(gradient))
        require(np.isfinite(norm) and norm > 0, 'Zero or nonfinite span gradient')
        result += gradient / norm
        norms.append(norm)
    return np.asarray(result / (len(cuts) - 1), dtype=np.float32), norms


def evaluate(prototypes, rows, operations):
    # Dot product of two mean unit-span vectors equals mean pairwise span cosine.
    data = prototypes.astype(np.float64)
    similarity = data @ data.T
    predictions, same_pairs, different_pairs = [], [], []
    for i, row in enumerate(rows):
        peers = [j for j, other in enumerate(rows) if i != j and other['step'] == row['step']]
        require(len(peers) == 7, 'Expected 7 same-step comparison samples')
        scores = {}
        for operation in operations:
            members = [j for j in peers if rows[j]['operation'] == operation]
            require(len(members) == (1 if operation == row['operation'] else 2), 'Unexpected within-step class counts')
            scores[operation] = float(np.mean(similarity[i, members]))
        ranked = sorted(operations, key=lambda op: (-scores[op], op))
        predictions.append({'sample_id': row['sample_id'], 'step': row['step'], 'operation': row['operation'],
                            'predicted_operation': ranked[0], 'class_scores': scores,
                            'top_two_score_margin': scores[ranked[0]] - scores[ranked[1]],
                            'correct': ranked[0] == row['operation']})
        for j in peers:
            if j <= i:
                continue
            (same_pairs if rows[j]['operation'] == row['operation'] else different_pairs).append(float(similarity[i, j]))
    require(len(same_pairs) == 8 and len(different_pairs) == 48, 'Unexpected pair counts')
    return {'correct': sum(row['correct'] for row in predictions), 'total': len(predictions),
            'correct_by_operation': {op: sum(p['correct'] for p in predictions if p['operation'] == op) for op in operations},
            'same_function_pair_count': len(same_pairs), 'different_function_pair_count': len(different_pairs),
            'mean_same_function_span_pair_cosine': float(np.mean(same_pairs)),
            'mean_different_function_span_pair_cosine': float(np.mean(different_pairs)),
            'predictions': predictions}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    bounded_cfg_path = ROOT / cfg['bounded_config']
    bounded_cfg = json.loads(bounded_cfg_path.read_text(encoding='utf8'))
    bounded = ROOT / cfg['bounded_span_dir']
    features = ROOT / cfg['source_feature_dir']
    capture = ROOT / cfg['capture_dir']
    dest = ROOT / cfg['output_dir']
    stage = dest.with_name(dest.name + '.partial')
    if dest.exists() or stage.exists():
        raise FileExistsError('Refusing to overwrite output or staging')
    summary = json.loads((bounded / 'summary.json').read_text(encoding='utf8'))
    contract = json.loads((features / 'contract.json').read_text(encoding='utf8'))
    require(summary['status'] == 'complete' and summary['config_sha256'] == sha(bounded_cfg_path), 'Bounded source config mismatch')
    require(summary['samples_sha256'] == sha(bounded / 'samples.jsonl'), 'Bounded samples hash mismatch')
    require(summary['features_inventory_sha256'] == sha(features / 'features.jsonl'), 'Feature inventory hash mismatch')
    require(summary['capture_summary_sha256'] == sha(capture / 'summary.json'), 'Capture hash mismatch')
    require(sorted(cfg['analysis_layers']) == sorted(contract['config']['heldout_parameter_layers']), 'Analysis layers are not the declared heldout coordinates')
    require(not set(cfg['analysis_layers']) & set(contract['config']['boundary_layers']), 'Boundary and analysis coordinates overlap')
    require(cfg['random_partitions_per_sample'] >= 1 and cfg['max_random_draws_per_sample'] >= cfg['random_partitions_per_sample'],
            'Invalid random-control budget')
    rows = [json.loads(line) for line in (bounded / 'samples.jsonl').read_text(encoding='utf8').splitlines() if line]
    require(len(rows) == cfg['expected_samples'] == 16 and all(row['status'] == 'segmented' for row in rows), 'Unexpected source sample inventory')
    require(len({row['sample_id'] for row in rows}) == len(rows), 'Duplicate sample ID')
    require(Counter((row['step'], row['operation']) for row in rows) == Counter({(step, op): 2 for step in (1, 2) for op in cfg['operations']}),
            'Expected two examples per operation within each training step')
    ranges = coordinate_ranges(capture / 'parameter_coordinates.json', cfg['analysis_layers'], cfg['expected_recorded_coordinates'])
    size = sum(end - start for start, end in ranges)
    modes = 1 + cfg['random_partitions_per_sample']
    prototypes = np.empty((modes, len(rows), size), dtype=np.float32)
    started = time.monotonic()
    sample_details = []
    for i, row in enumerate(rows):
        sample_dir = capture / 'sequences' / f"step_{row['step']:04d}_seq_{row['sequence_in_batch']:02d}"
        meta = json.loads((sample_dir / 'metadata.json').read_text(encoding='utf8'))
        require(meta['status'] == 'complete_sequence' and meta['sample_id'] == row['sample_id'], 'Capture sample mismatch')
        raw = np.load(sample_dir / 'token_gradients.npy', mmap_mode='r', allow_pickle=False)
        require(list(raw.shape) == meta['gradient_shape'] and raw.shape[1] == cfg['expected_recorded_coordinates'] and raw.dtype == np.float32,
                'Unexpected raw gradient shape or dtype')
        n = row['non_eos_tokens']
        require(raw.shape[0] == n + 1, 'Expected one excluded EOS token')
        with np.load(features / 'features' / row['feature_file'], allow_pickle=False) as f:
            norms = f['norm_boundary']
        require(len(norms) == n and np.isfinite(norms).all(), 'Boundary norm inventory mismatch')
        floor = max(bounded_cfg['absolute_gradient_norm_floor'], bounded_cfg['relative_gradient_norm_floor'] * float(np.max(norms)))
        mask = norms >= floor
        cuts = row['cuts_in_original_token_positions']
        require(cuts[0] == 0 and cuts[-1] == n, 'Source cuts do not cover sample')
        random, draws = random_cuts(cuts, mask, cfg, bounded_cfg, row['sample_id'])
        prefix = np.empty((n + 1, size), dtype=np.float64)
        prefix[0] = 0
        offset = 0
        for start, end in ranges:
            width = end - start
            prefix[1:, offset:offset + width] = raw[:n, start:end]
            offset += width
        np.cumsum(prefix[1:], axis=0, dtype=np.float64, out=prefix[1:])
        span_norms = None
        for k, current in enumerate([cuts] + random):
            prototypes[k, i], norms_current = span_prototype(prefix, current)
            if k == 0:
                span_norms = norms_current
        sample_details.append({'sample_id': row['sample_id'], 'step': row['step'], 'operation': row['operation'],
                               'tokens': n, 'segments': len(cuts) - 1, 'random_draws': draws,
                               'span_gradient_norm_min': min(span_norms), 'span_gradient_norm_max': max(span_norms)})
        del prefix, raw
        print('SPAN_SIGNAL_PROGRESS', json.dumps({'completed_samples': i + 1, 'total_samples': len(rows),
              'elapsed_seconds': round(time.monotonic() - started, 1)}), flush=True)
    bounded_result = evaluate(prototypes[0], rows, cfg['operations'])
    random_results = [evaluate(prototypes[i], rows, cfg['operations']) for i in range(1, modes)]
    counts = [result['correct'] for result in random_results]
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'bounded_samples_sha256': sha(bounded / 'samples.jsonl'),
              'coordinate_sha256': sha(capture / 'parameter_coordinates.json'),
              'analysis_parameter_coordinates': size, 'samples': len(rows), 'source_trajectory_steps': 2,
              'bounded': {k:v for k,v in bounded_result.items() if k != 'predictions'},
              'random_boundaries': {'repeats': len(random_results), 'correct_counts': counts,
                  'mean_correct': float(np.mean(counts)), 'median_correct': float(np.median(counts)),
                  'min_correct': min(counts), 'max_correct': max(counts),
                  'mean_same_function_span_pair_cosine': float(np.mean([x['mean_same_function_span_pair_cosine'] for x in random_results])),
                  'mean_different_function_span_pair_cosine': float(np.mean([x['mean_different_function_span_pair_cosine'] for x in random_results]))},
              'elapsed_seconds': round(time.monotonic() - started, 2), 'notes': cfg['notes']}
    stage.mkdir(parents=True)
    with (stage / 'predictions.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for condition, observation in [('bounded', bounded_result)] + [(f'random_{i:02d}', x) for i, x in enumerate(random_results, start=1)]:
            for prediction in observation['predictions']:
                out.write(json.dumps({'condition': condition, **prediction}, ensure_ascii=False, allow_nan=False) + '\n')
    with (stage / 'sample_details.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for record in sample_details:
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    result['predictions_sha256'] = sha(stage / 'predictions.jsonl')
    result['sample_details_sha256'] = sha(stage / 'sample_details.jsonl')
    (stage / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    stage.rename(dest)
    print('SPAN_FUNCTION_SIGNAL_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
