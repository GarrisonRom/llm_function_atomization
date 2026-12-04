#!/usr/bin/env python3
"""Discover variable-length spans from the recorded SFT token gradients.

Boundaries use one layer partition and no operation, text or answer-role
labels. A second partition scores proposed boundaries. Penalty selection uses
discovery materials only; the held-out materials were nonetheless part of the
original SFT trajectory. Results are exploratory and not model capabilities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
from transformers import AutoTokenizer


ROOT = Path.cwd()
CONFIG = ROOT / 'configs/training/gradient_span_discovery_v0_1.json'


def digest(*values):
    return hashlib.sha256('|'.join(map(str, values)).encode('utf8')).digest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
    os.replace(tmp, path)


def assign_steps(records, seed, discovery_per_cycle):
    steps = sorted({r['step'] for r in records})
    if steps != list(range(1, 51)) or discovery_per_cycle != 6:
        raise ValueError('Unexpected source trajectory or split contract')
    discovery = set()
    for cycle_offset in range(5):
        bucket = [step for step in steps if (step - 1) % 5 == cycle_offset]
        bucket.sort(key=lambda step: digest(seed, step))
        discovery.update(bucket[:discovery_per_cycle])
    return {step: ('discovery' if step in discovery else 'heldout') for step in steps}


def reliable(norm, relative, absolute):
    if not len(norm):
        return np.zeros(0, dtype=bool), absolute
    floor = max(absolute, relative * float(np.max(norm)))
    return np.isfinite(norm) & (norm >= floor), floor


def cost_matrix(gram):
    n = len(gram)
    integral = np.zeros((n + 1, n + 1), dtype=np.float64)
    integral[1:, 1:] = np.asarray(gram, dtype=np.float64).cumsum(axis=0).cumsum(axis=1)
    return integral


def partition(gram, penalty, min_points=2):
    """Minimize sum of directional dispersion plus a fixed cost per boundary."""
    n = len(gram)
    if n < 2 * min_points:
        return [0, n]
    integral = cost_matrix(gram)
    dp = np.full(n + 1, np.inf, dtype=np.float64)
    previous = np.full(n + 1, -1, dtype=np.int64)
    dp[0] = -penalty
    for right in range(min_points, n + 1):
        left = np.arange(0, right - min_points + 1, dtype=np.int64)
        valid = np.isfinite(dp[left])
        left = left[valid]
        if not len(left):
            continue
        count = right - left
        square = integral[right, right] - integral[left, right] - integral[right, left] + integral[left, left]
        within = np.maximum(0.0, count - square / count)
        values = dp[left] + within + penalty
        best = int(np.argmin(values))
        dp[right] = values[best]
        previous[right] = left[best]
    if previous[n] < 0:
        return [0, n]
    cuts = [n]
    while cuts[-1] > 0:
        cuts.append(int(previous[cuts[-1]]))
    return list(reversed(cuts))


def score(gram, available, cuts):
    """Mean off-diagonal cosine in held-out coordinates, weighted by token pairs."""
    total = 0.0
    pairs = 0
    for left, right in zip(cuts[:-1], cuts[1:]):
        idx = np.flatnonzero(available[left:right]) + left
        n = len(idx)
        if n < 2:
            continue
        matrix = gram[np.ix_(idx, idx)].astype(np.float64, copy=False)
        total += float(matrix.sum() - np.trace(matrix))
        pairs += n * (n - 1)
    return (float(total / pairs), pairs) if pairs else (None, 0)


def random_partition(n, k, min_points, rng):
    if k <= 1:
        return [0, n]
    remainder = n - k * min_points
    if remainder < 0:
        raise ValueError('Random control cannot match segment count')
    bars = np.sort(rng.choice(remainder + k - 1, size=k - 1, replace=False))
    extras = np.diff(np.concatenate(([-1], bars, [remainder + k - 1]))) - 1
    return [0] + [int(value) for value in np.cumsum(extras + min_points)]


def task_rng(seed, sample_id, purpose, penalty=''):
    key = digest(seed, sample_id, purpose, penalty)
    return np.random.default_rng(int.from_bytes(key[:8], 'big'))


def prepare(info, data, relative, absolute, reverse=False):
    if reverse:
        train_gram, validation_gram = data['gram_heldout'], data['gram_boundary']
        train_norm, validation_norm = data['norm_heldout'], data['norm_boundary']
    else:
        train_gram, validation_gram = data['gram_boundary'], data['gram_heldout']
        train_norm, validation_norm = data['norm_boundary'], data['norm_heldout']
    train_mask, train_floor = reliable(train_norm, relative, absolute)
    validation_mask, validation_floor = reliable(validation_norm, relative, absolute)
    positions = np.flatnonzero(train_mask)
    return {'positions': positions, 'train': train_gram[np.ix_(positions, positions)],
            'validation': validation_gram[np.ix_(positions, positions)],
            'validation_available': validation_mask[positions], 'train_floor': train_floor,
            'validation_floor': validation_floor, 'total_tokens': len(train_norm)}


def analyze_one(info, prepared, penalty, cfg, do_permutations=False):
    positions = prepared['positions']
    n = len(positions)
    minimum = cfg['minimum_reliable_tokens_per_segment']
    if n < 2 * minimum:
        return {'status': 'insufficient_train_signal', 'reliable_tokens': n}
    cuts = partition(prepared['train'], penalty, minimum)
    k = len(cuts) - 1
    value, pairs = score(prepared['validation'], prepared['validation_available'], cuts)
    if value is None:
        return {'status': 'insufficient_validation_signal', 'reliable_tokens': n,
                'segments': k, 'cuts': cuts}
    rng = task_rng(cfg['random_seed'], info['sample_id'], 'random_boundaries', penalty)
    controls, first_random = [], None
    for _ in range(cfg['random_control_repeats']):
        random_cuts = random_partition(n, k, minimum, rng)
        if first_random is None:
            first_random = random_cuts
        control, control_pairs = score(prepared['validation'], prepared['validation_available'], random_cuts)
        if control is not None:
            controls.append(control)
    if not controls:
        return {'status': 'insufficient_random_control', 'reliable_tokens': n, 'segments': k, 'cuts': cuts}
    result = {'status': 'eligible', 'reliable_tokens': n, 'validation_reliable_tokens': int(prepared['validation_available'].sum()),
              'train_floor': prepared['train_floor'], 'validation_floor': prepared['validation_floor'],
              'segments': k, 'cuts': cuts, 'random_cuts': first_random,
              'validation_cohesion': value, 'validation_token_pairs': pairs,
              'random_boundary_cohesion_mean': float(np.mean(controls)),
              'random_boundary_gain': float(value - np.mean(controls)),
              'random_boundary_valid_repeats': len(controls)}
    if do_permutations:
        rng = task_rng(cfg['random_seed'], info['sample_id'], 'token_order_permutation', penalty)
        shuffled_scores, shuffled_segment_counts = [], []
        for _ in range(cfg['permutation_control_repeats']):
            order = rng.permutation(n)
            train = prepared['train'][np.ix_(order, order)]
            validation = prepared['validation'][np.ix_(order, order)]
            available = prepared['validation_available'][order]
            shuffled_cuts = partition(train, penalty, minimum)
            shuffled, _ = score(validation, available, shuffled_cuts)
            if shuffled is not None:
                shuffled_scores.append(shuffled)
                shuffled_segment_counts.append(len(shuffled_cuts) - 1)
        result.update({'permutation_cohesion_mean': float(np.mean(shuffled_scores)) if shuffled_scores else None,
                       'permutation_gain': float(value - np.mean(shuffled_scores)) if shuffled_scores else None,
                       'permutation_valid_repeats': len(shuffled_scores),
                       'permutation_segment_count_mean': float(np.mean(shuffled_segment_counts)) if shuffled_segment_counts else None})
    return result


def group_average(items, metric):
    groups = defaultdict(list)
    for item in items:
        value = item.get(metric)
        if item['status'] == 'eligible' and value is not None:
            groups[item['pair_id']].append(float(value))
    means = [float(np.mean(v)) for v in groups.values()]
    return {'groups': len(means), 'mean': float(np.mean(means)) if means else None,
            'median': float(np.median(means)) if means else None,
            'positive_groups': sum(x > 0 for x in means)}


def aggregate(items):
    statuses = Counter(x['status'] for x in items)
    usable = [x for x in items if x['status'] == 'eligible']
    multi = [x for x in usable if x['segments'] >= 2]
    all_tokens = sum(x['total_tokens'] for x in items)
    reliable_tokens = sum(x.get('reliable_tokens', 0) for x in items)
    return {'sequences': len(items), 'statuses': dict(sorted(statuses.items())),
            'eligible_sequences': len(usable), 'segmented_sequences': len(multi),
            'target_tokens_excluding_eos': all_tokens, 'reliable_train_tokens': reliable_tokens,
            'reliable_fraction': reliable_tokens / all_tokens if all_tokens else None,
            'segment_count_distribution': dict(sorted(Counter(str(x['segments']) for x in usable).items(), key=lambda x: int(x[0]))),
            'random_boundary_gain_by_material': group_average(usable, 'random_boundary_gain'),
            'permutation_gain_by_material': group_average(usable, 'permutation_gain')}


def to_token_spans(info, data, prepared, cuts, tokenizer):
    positions = prepared['positions']
    ids = data['target_ids']
    total = len(ids)
    nominal = [0]
    ambiguous = []
    for cut in cuts[1:-1]:
        lower, upper = int(positions[cut - 1]) + 1, int(positions[cut])
        ambiguous.append({'min_boundary': lower, 'max_boundary': upper, 'uncertain_gap_tokens': upper - lower})
        nominal.append((lower + upper) // 2)
    nominal.append(total)
    spans = []
    for i, (left, right) in enumerate(zip(nominal[:-1], nominal[1:])):
        a, b = cuts[i], cuts[i + 1]
        spans.append({'span_index': i, 'token_start_inclusive': left, 'token_end_exclusive': right,
                      'token_length': right - left, 'reliable_train_tokens': int(b - a),
                      'reliable_validation_tokens': int(prepared['validation_available'][a:b].sum()),
                      'reference_text': tokenizer.decode(ids[left:right].tolist(), skip_special_tokens=False),
                      'boundary_after_uncertainty': ambiguous[i] if i < len(ambiguous) else None})
    return spans


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    dest = ROOT / cfg['output_directory']
    if json.loads((dest / 'feature_status.json').read_text(encoding='utf8'))['status'] != 'complete':
        raise ValueError('Gradient Gram extraction is not complete')
    output = dest / 'segmentation'
    if output.exists():
        raise FileExistsError('Refusing to overwrite existing segmentation')
    records = [json.loads(line) for line in (dest / 'features.jsonl').read_text(encoding='utf8').splitlines() if line]
    if len(records) != 400 or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Unexpected feature inventory')
    split = assign_steps(records, cfg['selection_seed'], cfg['discovery_steps_per_family_cycle'])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_tokenizer'], local_files_only=True)
    output.mkdir()
    state = {'status': 'running', 'stage': 'loading_and_selecting_penalty'}
    write_json(dest / 'segmentation_status.json', state)
    started = time.monotonic()
    try:
        cache = []
        for info in records:
            with np.load(dest / 'features' / info['feature_file']) as archive:
                data = {key: archive[key] for key in archive.files}
            cache.append((info, data))
        candidates = []
        for penalty in cfg['candidate_boundary_penalties']:
            evaluated = []
            for info, data in cache:
                if split[info['step']] != 'discovery':
                    continue
                prepared = prepare(info, data, cfg['relative_norm_floor'], cfg['absolute_norm_floor'])
                result = analyze_one(info, prepared, penalty, cfg)
                evaluated.append({**info, **result, 'total_tokens': prepared['total_tokens']})
            summary = aggregate(evaluated)
            candidates.append({'penalty': penalty, 'summary': summary})
            print('PENALTY_DISCOVERY', penalty, json.dumps(summary, ensure_ascii=False), flush=True)
        eligible = [c for c in candidates if c['summary']['random_boundary_gain_by_material']['mean'] is not None]
        if not eligible:
            raise RuntimeError('No discovery material had enough signal to select a penalty')
        selected = max(eligible, key=lambda c: (c['summary']['random_boundary_gain_by_material']['mean'], c['penalty']))['penalty']
        state.update({'stage': 'evaluating_heldout_materials', 'selected_penalty': selected})
        write_json(dest / 'segmentation_status.json', state)
        result_records, scenarios = [], defaultdict(list)
        with (output / 'samples.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for info, data in cache:
                case = split[info['step']]
                for name, relative, reverse in (
                    ('primary', cfg['relative_norm_floor'], False),
                    ('smaller_norm_floor_sensitivity', cfg['sensitivity_relative_norm_floor'], False),
                    ('reversed_layer_partition', cfg['relative_norm_floor'], True)):
                    prepared = prepare(info, data, relative, cfg['absolute_norm_floor'], reverse=reverse)
                    value = analyze_one(info, prepared, selected, cfg, do_permutations=(name == 'primary'))
                    row = {**info, **value, 'split': case, 'scenario': name, 'total_tokens': prepared['total_tokens']}
                    scenarios[(case, name)].append(row)
                    if name == 'primary':
                        if row['status'] == 'eligible':
                            row['spans'] = to_token_spans(info, data, prepared, row['cuts'], tokenizer)
                            row['random_control_spans'] = to_token_spans(info, data, prepared, row['random_cuts'], tokenizer)
                        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                        result_records.append(row)
        report = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'selected_penalty': selected, 'penalty_candidates_discovery': candidates,
                  'split_by_step': split,
                  'summary_by_split_and_scenario': {case + '/' + name: aggregate(rows) for (case, name), rows in sorted(scenarios.items())},
                  'by_operation_after_segmentation': {case + '/' + op: aggregate([x for x in scenarios[(case, 'primary')] if x['operation'] == op])
                      for case in ('discovery', 'heldout') for op in ('produce', 'judge', 'choose', 'change')},
                  'notes': cfg['notes'] + [
                      'The boundary score is optimized by construction; within-fit improvement alone is not evidence of structure.',
                      'The analysis holdout consists of groups in the same SFT trajectory, not an independently trained model or final test.',
                      'Reference text is shown only after boundaries are determined; it was not an input to segmentation.',
                      'Nominal text boundaries inside low-signal gaps are uncertain and are reported as intervals.',
                      'The same penalty is used for sensitivity analyses; no claim that it is optimal for the reversed layer subset.',
                  ],
                  'elapsed_seconds': round(time.monotonic() - started, 1)}
        write_json(output / 'summary.json', report)
        state.update({'status': 'complete', 'stage': 'complete', 'selected_penalty': selected,
                      'elapsed_seconds': round(time.monotonic() - started, 1)})
        write_json(dest / 'segmentation_status.json', state)
        print('SEGMENTATION_COMPLETE', json.dumps({'penalty': selected,
              'summary_by_split_and_scenario': report['summary_by_split_and_scenario'],
              'elapsed_seconds': state['elapsed_seconds']}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update({'status': 'failed', 'exception_type': type(exc).__name__, 'message': str(exc),
                      'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - started, 1)})
        write_json(dest / 'segmentation_status.json', state)
        raise


if __name__ == '__main__':
    main()
