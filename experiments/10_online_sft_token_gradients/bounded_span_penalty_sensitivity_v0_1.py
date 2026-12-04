#!/usr/bin/env python3
"""Check penalty sensitivity under the requested 5–15 token hard bounds."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_bounded_gradient_spans_v0_1.json'
MODULE = ROOT / 'experiments/10_online_sft_token_gradients/discover_bounded_natural_spans_v0_1.py'
OUTPUT = ROOT / 'outputs/experiments/research_reset_v0_1/natural_bounded_span_penalty_sensitivity_v0_1'
PENALTIES = (0.5, 1.0, 2.0, 4.0)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    stage = OUTPUT.with_name(OUTPUT.name + '.partial')
    if OUTPUT.exists() or stage.exists():
        raise FileExistsError('Refusing to overwrite existing results')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    features = ROOT / cfg['source_feature_dir']
    infos = [json.loads(line) for line in (features / 'features.jsonl').read_text(encoding='utf8').splitlines() if line]
    if len(infos) != 16 or len({info['sample_id'] for info in infos}) != 16:
        raise ValueError('Unexpected feature inventory')
    spec = importlib.util.spec_from_file_location('bounded_gradient_spans', MODULE)
    bounded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bounded)
    rows = []
    for info in infos:
        with np.load(features / 'features' / info['feature_file'], allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        norm, _ = bounded.norm_mask(data['norm_boundary'], cfg['relative_gradient_norm_floor'], cfg['absolute_gradient_norm_floor'])
        norm_b, _ = bounded.norm_mask(data['norm_heldout'], cfg['relative_gradient_norm_floor'], cfg['absolute_gradient_norm_floor'])
        available = norm & norm_b
        for penalty in PENALTIES:
            cuts = bounded.partition(data['gram_boundary'], norm, cfg['min_tokens_inclusive'], cfg['max_tokens_inclusive'],
                                     cfg['minimum_reliable_gradient_tokens_per_span'], penalty)
            if cuts is None:
                rows.append({'sample_id': info['sample_id'], 'penalty': penalty, 'status': 'no_feasible_partition'})
                continue
            lengths = np.diff(cuts).astype(int).tolist()
            if min(lengths) < cfg['min_tokens_inclusive'] or max(lengths) > cfg['max_tokens_inclusive'] or cuts[-1] != len(norm):
                raise ValueError('Partition does not obey requested bounds')
            value, _ = bounded.score(data['gram_heldout'], available, cuts)
            random_values, _, _ = bounded.controls(info, data['gram_heldout'], available, norm, cuts, cfg)
            rows.append({'sample_id': info['sample_id'], 'step': info['step'], 'operation': info['operation'],
                         'penalty': penalty, 'status': 'segmented', 'lengths': lengths, 'cuts': cuts,
                         'holdout_gain_vs_length_matched_random': float(value - np.mean(random_values)) if value is not None and random_values else None,
                         'valid_controls': len(random_values)})
    summary = {}
    for penalty in PENALTIES:
        subset = [row for row in rows if row['penalty'] == penalty and row['status'] == 'segmented']
        lengths = [length for row in subset for length in row['lengths']]
        gains = [row['holdout_gain_vs_length_matched_random'] for row in subset if row['holdout_gain_vs_length_matched_random'] is not None]
        summary[str(penalty)] = {
            'sequences': len(subset), 'segments': len(lengths),
            'mean_segments_per_sequence': len(lengths) / len(subset) if subset else None,
            'median_span_tokens': float(statistics.median(lengths)) if lengths else None,
            'fraction_at_minimum': lengths.count(cfg['min_tokens_inclusive']) / len(lengths) if lengths else None,
            'fraction_at_maximum': lengths.count(cfg['max_tokens_inclusive']) / len(lengths) if lengths else None,
            'span_length_counts': dict(sorted(Counter(lengths).items())),
            'informative_control_sequences': len(gains),
            'mean_holdout_gain_vs_length_matched_random': float(np.mean(gains)) if gains else None,
        }
    stage.mkdir(parents=True)
    with (stage / 'samples.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_config_sha256': sha(CONFIG), 'partition_script_sha256': sha(MODULE),
              'script_sha256': sha(Path(__file__)), 'source_features_sha256': sha(features / 'features.jsonl'),
              'samples_sha256': sha(stage / 'samples.jsonl'), 'penalties': summary,
              'notes': ['The hard 5–15 original-token bounds are the same for every penalty.',
                        'Sixteen samples are from one SFT trajectory, and the heldout layers belong to the same model.',
                        'This is a sensitivity check, not independent performance evaluation or automatic penalty selection.',
                        'Random comparisons permute actual span lengths and require at least two reliable boundary-layer tokens per span.']}
    (stage / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    stage.rename(OUTPUT)
    print('BOUNDED_PENALTY_SENSITIVITY_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
