#!/usr/bin/env python3
"""Segment recorded SFT token gradients with hard original-token length bounds.

Only gradient Gram matrices and their norms choose boundaries. Token text and
function labels are used for reporting after segmentation. This script never
loads model weights, recomputes gradients, or changes the training objective.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_bounded_gradient_spans_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def norm_mask(norm, relative, absolute):
    require(norm.ndim == 1 and len(norm) > 0, 'Invalid gradient-norm shape')
    require(np.isfinite(norm).all() and np.all(norm >= 0), 'Invalid gradient norm')
    floor = max(absolute, relative * float(np.max(norm)))
    return norm >= floor, floor


def integral_matrix(gram):
    result = np.zeros((gram.shape[0] + 1, gram.shape[0] + 1), dtype=np.float64)
    result[1:, 1:] = np.asarray(gram, dtype=np.float64).cumsum(0).cumsum(1)
    return result


def partition(gram, mask, min_tokens, max_tokens, min_good, penalty):
    """Find a minimum-dispersion partition in the full, unfiltered token space."""
    total = len(mask)
    if total < min_tokens:
        return None
    positions = np.flatnonzero(mask)
    good_gram = gram[np.ix_(positions, positions)]
    integral = integral_matrix(good_gram)
    # prefix[t] counts reliable tokens in original token positions [0, t).
    prefix = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    dp = np.full(total + 1, np.inf, dtype=np.float64)
    previous = np.full(total + 1, -1, dtype=np.int64)
    dp[0] = -penalty
    for right in range(min_tokens, total + 1):
        left = np.arange(max(0, right - max_tokens), right - min_tokens + 1, dtype=np.int64)
        counts = prefix[right] - prefix[left]
        usable = np.isfinite(dp[left]) & (counts >= min_good)
        left, counts = left[usable], counts[usable]
        if not len(left):
            continue
        a, b = prefix[left], prefix[right]
        square = integral[b, b] - integral[a, b] - integral[b, a] + integral[a, a]
        dispersion = np.maximum(0.0, counts - square / counts)
        values = dp[left] + dispersion + penalty
        chosen = int(np.argmin(values))
        previous[right] = left[chosen]
        dp[right] = values[chosen]
    if previous[total] < 0:
        return None
    cuts = [total]
    while cuts[-1] > 0:
        parent = int(previous[cuts[-1]])
        require(0 <= parent < cuts[-1], 'Invalid dynamic-program backtrace')
        cuts.append(parent)
    cuts.reverse()
    return cuts


def score(gram, available, cuts):
    """Pair-weighted mean within-span cosine in recorded holdout layers."""
    total, pairs = 0.0, 0
    for left, right in zip(cuts[:-1], cuts[1:]):
        ids = np.flatnonzero(available[left:right]) + left
        if len(ids) < 2:
            continue
        matrix = gram[np.ix_(ids, ids)].astype(np.float64, copy=False)
        total += float(matrix.sum() - np.trace(matrix))
        pairs += len(ids) * (len(ids) - 1)
    return (float(total / pairs), pairs) if pairs else (None, 0)


def controls(info, gram, available, train_mask, cuts, cfg):
    lengths = np.diff(cuts)
    # The same multiset of lengths produces only one boundary ordering.
    if len(lengths) < 2 or len(set(lengths.tolist())) == 1:
        return [], 0, 0
    seed = hashlib.sha256((cfg['random_seed'] + '|' + info['sample_id']).encode('utf8')).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
    prefix = np.concatenate(([0], np.cumsum(train_mask, dtype=np.int64)))
    seen, values, draws = {tuple(cuts)}, [], 0
    while len(values) < cfg['random_control_target_unique'] and draws < cfg['random_control_max_draws']:
        draws += 1
        candidate = [0] + np.cumsum(rng.permutation(lengths)).astype(int).tolist()
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        if np.any(np.diff(prefix[candidate]) < cfg['minimum_reliable_gradient_tokens_per_span']):
            continue
        value, _ = score(gram, available, candidate)
        if value is not None:
            values.append(value)
    return values, len(seen) - 1, draws


def spans_for_cuts(cuts, target_ids, train_mask, heldout_mask, tokenizer, cfg):
    result = []
    positions = np.flatnonzero(train_mask)
    for i, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        item = {'span_index': i, 'token_start_inclusive': left,
                'token_end_exclusive': right, 'token_length': right - left,
                'reliable_boundary_tokens': int(train_mask[left:right].sum()),
                'reliable_heldout_tokens': int(heldout_mask[left:right].sum()),
                'reference_text': tokenizer.decode(target_ids[left:right].tolist(), skip_special_tokens=False)}
        if i < len(cuts) - 2:
            next_cut = cuts[i + 2]
            midpoint = int(np.searchsorted(positions, right))
            require(0 < midpoint < len(positions), 'Interior boundary lacks reliable neighbors')
            lower = max(int(positions[midpoint - 1]) + 1, left + cfg['min_tokens_inclusive'],
                        next_cut - cfg['max_tokens_inclusive'])
            upper = min(int(positions[midpoint]), left + cfg['max_tokens_inclusive'],
                        next_cut - cfg['min_tokens_inclusive'])
            require(lower <= right <= upper, 'Invalid low-gradient boundary interval')
            item['boundary_after_low_signal_interval'] = {'min_inclusive': lower, 'max_inclusive': upper,
                                                          'ambiguous_positions': upper - lower}
        else:
            item['boundary_after_low_signal_interval'] = None
        result.append(item)
    return result


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    minimum, maximum = cfg['min_tokens_inclusive'], cfg['max_tokens_inclusive']
    require(type(minimum) is int and type(maximum) is int and 1 <= minimum <= maximum,
            'Invalid hard token-length bounds')
    require(type(cfg['minimum_reliable_gradient_tokens_per_span']) is int
            and 2 <= cfg['minimum_reliable_gradient_tokens_per_span'] <= maximum,
            'Invalid minimum reliable-gradient count')
    require(cfg['boundary_penalty'] >= 0 and math.isfinite(cfg['boundary_penalty']), 'Invalid penalty')
    require(cfg['relative_gradient_norm_floor'] > 0 and cfg['absolute_gradient_norm_floor'] > 0,
            'Invalid gradient norm thresholds')
    require(type(cfg['random_control_target_unique']) is int and cfg['random_control_target_unique'] > 0
            and type(cfg['random_control_max_draws']) is int and cfg['random_control_max_draws'] > 0,
            'Invalid random control budget')
    features, capture, destination = (ROOT / cfg[k] for k in ('source_feature_dir', 'source_capture_dir', 'output_directory'))
    stage = destination.with_name(destination.name + '.partial')
    if destination.exists() or stage.exists():
        raise FileExistsError('Refusing to overwrite output or staging')
    feature_status = json.loads((features / 'feature_status.json').read_text(encoding='utf8'))
    capture_summary = json.loads((capture / 'summary.json').read_text(encoding='utf8'))
    contract = json.loads((features / 'contract.json').read_text(encoding='utf8'))
    require(feature_status['status'] == capture_summary['status'] == 'complete', 'Incomplete source')
    require(cfg['exclude_terminal_eos'] is True and contract['config']['exclude_terminal_eos'] is True,
            'Expected stored features with terminal EOS removed')
    require(contract['source_summary_sha256'] == sha(capture / 'summary.json'), 'Capture provenance mismatch')
    infos = [json.loads(line) for line in (features / 'features.jsonl').read_text(encoding='utf8').splitlines() if line]
    require(len(infos) == capture_summary['completed_sequences'] and len(infos) == 16, 'Unexpected source inventory')
    require(len({item['sample_id'] for item in infos}) == len(infos), 'Duplicate source sample')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['tokenizer'], local_files_only=True)
    started = time.monotonic()
    records = []
    for info in infos:
        with np.load(features / 'features' / info['feature_file'], allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        ids = data['target_ids']
        n = len(ids)
        gram, heldout_gram = data['gram_boundary'], data['gram_heldout']
        require(ids.ndim == 1 and n == info['analyzed_tokens_excluding_eos'], 'Token inventory mismatch')
        require(gram.shape == heldout_gram.shape == (n, n), 'Gradient matrix shape mismatch')
        require(np.isfinite(gram).all() and np.isfinite(heldout_gram).all(), 'Nonfinite gradient matrix')
        boundary_mask, boundary_floor = norm_mask(data['norm_boundary'], cfg['relative_gradient_norm_floor'], cfg['absolute_gradient_norm_floor'])
        holdout_mask, holdout_floor = norm_mask(data['norm_heldout'], cfg['relative_gradient_norm_floor'], cfg['absolute_gradient_norm_floor'])
        require(len(boundary_mask) == len(holdout_mask) == n, 'Gradient-norm length mismatch')
        # Match the previous analysis: heldout scoring uses positions reliable
        # in both boundary and heldout coordinate groups.
        heldout_available = boundary_mask & holdout_mask
        cuts = partition(gram, boundary_mask, minimum, maximum,
                         cfg['minimum_reliable_gradient_tokens_per_span'], cfg['boundary_penalty'])
        record = {**info, 'non_eos_tokens': n, 'reliable_boundary_tokens': int(boundary_mask.sum()),
                  'boundary_norm_floor': boundary_floor, 'holdout_norm_floor': holdout_floor}
        if cuts is None:
            record.update({'status': 'too_short' if n < minimum else 'no_feasible_partition_given_signal_and_lengths', 'spans': []})
        else:
            lengths = np.diff(cuts)
            require(cuts[0] == 0 and cuts[-1] == n and np.all((lengths >= minimum) & (lengths <= maximum)),
                    'Partition violates full coverage or token length bounds')
            span_list = spans_for_cuts(cuts, ids, boundary_mask, heldout_available, tokenizer, cfg)
            require(all(s['reliable_boundary_tokens'] >= cfg['minimum_reliable_gradient_tokens_per_span'] for s in span_list),
                    'A segment lacks sufficient gradient signal')
            value, token_pairs = score(heldout_gram, heldout_available, cuts)
            random_values, unique_candidates, draws = controls(info, heldout_gram, heldout_available, boundary_mask, cuts, cfg)
            record.update({'status': 'segmented', 'cuts_in_original_token_positions': cuts, 'segments': len(span_list),
                           'spans': span_list, 'heldout_layer_cohesion': value, 'heldout_token_pairs': token_pairs,
                           'length_matched_valid_unique_controls': len(random_values),
                           'length_matched_unique_candidates_tried': unique_candidates, 'random_draws': draws,
                           'length_matched_random_mean': float(np.mean(random_values)) if random_values else None,
                           'length_matched_gain': float(value - np.mean(random_values)) if value is not None and random_values else None})
        records.append(record)
    segmented = [r for r in records if r['status'] == 'segmented']
    span_lengths = [s['token_length'] for r in segmented for s in r['spans']]
    gains = [r['length_matched_gain'] for r in segmented if r['length_matched_gain'] is not None]
    ambiguous = [s['boundary_after_low_signal_interval']['ambiguous_positions'] for r in segmented for s in r['spans']
                 if s['boundary_after_low_signal_interval'] is not None]
    report = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'features_inventory_sha256': sha(features / 'features.jsonl'),
              'capture_summary_sha256': sha(capture / 'summary.json'),
              'sequences': len(records), 'status_counts': dict(Counter(r['status'] for r in records)),
              'segmented_tokens': sum(r['non_eos_tokens'] for r in segmented),
              'segments': len(span_lengths), 'span_length_counts': dict(sorted(Counter(span_lengths).items())),
              'span_length_min': min(span_lengths) if span_lengths else None,
              'span_length_median': float(statistics.median(span_lengths)) if span_lengths else None,
              'span_length_max': max(span_lengths) if span_lengths else None,
              'fraction_spans_at_minimum': span_lengths.count(minimum) / len(span_lengths) if span_lengths else None,
              'fraction_spans_at_maximum': span_lengths.count(maximum) / len(span_lengths) if span_lengths else None,
              'boundaries_with_low_signal_ambiguity': sum(value > 0 for value in ambiguous),
              'interior_boundaries': len(ambiguous),
              'informative_length_matched_controls_sequences': len(gains),
              'mean_heldout_layer_gain_vs_length_matched_random': float(np.mean(gains)) if gains else None,
              'operation_counts': dict(Counter(r['operation'] for r in segmented)),
              'elapsed_seconds': round(time.monotonic() - started, 2), 'notes': cfg['notes']}
    stage.mkdir(parents=True)
    with (stage / 'samples.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    report['samples_sha256'] = sha(stage / 'samples.jsonl')
    (stage / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    stage.rename(destination)
    print('BOUNDED_SPANS_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
