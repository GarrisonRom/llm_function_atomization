#!/usr/bin/env python3
"""Paired bootstrap summaries of the held-out per-sample reference losses."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def paired_interval(by_family, generator, reps=2000):
    arrays = [np.asarray(values, dtype=np.float64) for _, values in sorted(by_family.items())]
    if not arrays or any(not len(x) or not np.isfinite(x).all() for x in arrays):
        raise ValueError('invalid paired differences')
    weights = np.asarray([len(x) for x in arrays], dtype=np.float64)
    weights /= weights.sum()
    bootstrap = np.zeros(reps, dtype=np.float64)
    for weight, values in zip(weights, arrays, strict=True):
        idx = generator.integers(0, len(values), size=(reps, len(values)))
        bootstrap += weight * values[idx].mean(axis=1)
    all_values = np.concatenate(arrays)
    return {'n': len(all_values), 'mean_delta': float(all_values.mean()), 'median_delta': float(np.median(all_values)),
            'ci95_stratified_sample_bootstrap': [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            'lower_nll': int((all_values < -1e-6).sum()), 'higher_nll': int((all_values > 1e-6).sum()),
            'approximately_equal': int((np.abs(all_values) <= 1e-6).sum())}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    dest = run / 'reference_likelihood_analysis_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    results = {}
    rng = np.random.default_rng(cfg['seed'])
    for op in cfg['operations']:
        folder = run / 'reference_likelihood' / op
        meta = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
        source = folder / 'per_sample.jsonl'
        if meta['status'] != 'complete_exploratory' or meta['per_sample_sha256'] != sha(source):
            raise ValueError('likelihood provenance mismatch')
        grouped = defaultdict(dict)
        with source.open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                cond, sample = row['condition'], row['sample_id']
                if sample in grouped[cond]:
                    raise ValueError('duplicate sample for condition')
                grouped[cond][sample] = row
        baseline = grouped['base']
        if len(baseline) != 450:
            raise ValueError('unexpected evaluation size')
        results[op] = {}
        for condition in meta['conditions']:
            if set(grouped[condition]) != set(baseline):
                raise ValueError('paired sample mismatch')
            results[op][condition] = {}
            for field in ('full_answer_nll', 'primary_span_nll'):
                diffs, values = defaultdict(list), []
                for sample, row in grouped[condition].items():
                    ref, actual = baseline[sample][field], row[field]
                    if ref is None or actual is None:
                        if ref is not None or actual is not None:
                            raise ValueError('inconsistent role coverage')
                        continue
                    diffs[row['task_family']].append(float(actual) - float(ref))
                    values.append(float(actual))
                result = paired_interval(diffs, rng)
                result['mean_nll'] = float(np.mean(values))
                results[op][condition][field] = result
    output = {'status': 'complete_exploratory', 'seed': cfg['seed'], 'bootstrap_replicates': 2000,
              'units': 'mean of per-sample token-mean NLL; differences are condition minus base',
              'analysis': results,
              'limitations': ['Bootstrap resamples held-out candidate samples within known task families; it does not capture new families or data generation uncertainty.',
                              'Reference NLL measures probability of a particular candidate reference under teacher forcing, not task accuracy.',
                              'Automatic annotations and references are not fully independently reviewed.']}
    path = dest / 'summary.json'
    with path.open('x', encoding='utf8') as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print('LIKELIHOOD_ANALYSIS_COMPLETE', path, flush=True)
    for op in cfg['operations']:
        for cond in ('base', 'primary', 'whole', 'random', 'forward_only', 'other_function'):
            print('RESULT', op, cond, json.dumps(results[op][cond]['full_answer_nll'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
