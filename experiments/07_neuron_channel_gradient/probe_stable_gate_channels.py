#!/usr/bin/env python3
"""Probe held-out task families with sparse, training-selected gate sensitivities.

This is an offline supervised diagnostic, not a trainable router or an adapter
intervention. Channel selection and prototypes use only the four training
families other than the held-out family. No final test data is read.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

import numpy as np


ROOT = Path('/root/autodl-tmp/llm_function_atomization')
OBS_CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
MODES = ('whole', 'span')
LAYERS, CHANNELS = 28, 6144
DIM = LAYERS * CHANNELS
SIZES = (256, 1024, 4096, 16384)
RANDOM_DRAWS = 3
SEED = 20261119


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def unit_rows(x):
    norms = np.linalg.norm(x, axis=1)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > 1e-20)
    if not valid.all():
        return None
    return x / norms[:, None]


def load_gate(archive, mode):
    x = archive[mode + '_gate'].reshape(4, DIM).astype(np.float32, copy=False)
    return unit_rows(x)


def matrix_stats(matrix, unavailable=0):
    totals = matrix.sum(axis=1)
    return {'matrix': matrix.tolist(), 'n_scored': int(matrix.sum()),
            'n_unavailable': int(unavailable),
            'accuracy': float(np.trace(matrix) / matrix.sum()) if matrix.sum() else None,
            'recall': {op: (float(matrix[i, i] / totals[i]) if totals[i] else None)
                       for i, op in enumerate(OPS)}}


def run(state):
    obs = json.loads(OBS_CONFIG.read_text(encoding='utf8'))
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if state not in [c['name'] for c in obs['checkpoints']]:
        raise ValueError('unknown checkpoint')
    families = tuple(obs['families'])
    origin = ROOT / obs['output_directory']
    files = sorted((origin / 'shards' / state).glob('*.npz'))
    expected = len(families) * (obs['train_groups_per_family'] + obs['development_groups_per_family'])
    if len(files) != expected:
        raise ValueError('incomplete observation shards')
    baseline_path = origin / 'classification_v0_1' / state / 'summary.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf8'))
    if baseline.get('status') != 'complete_exploratory':
        raise ValueError('missing completed full-channel baseline')
    dest = ROOT / cfg['run_directory'] / 'channel_feature_controls_v0_1' / state
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    sums = {mode: np.zeros((len(families), 4, DIM), dtype=np.float64) for mode in MODES}
    counts = {mode: Counter() for mode in MODES}
    exclusions = Counter()
    dev = []
    for number, path in enumerate(files, 1):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes().decode('utf8'))
            if (len(meta) != 4 or tuple(m['operation'] for m in meta) != OPS
                    or len({m['pair_id'] for m in meta}) != 1
                    or len({m['split'] for m in meta}) != 1
                    or len({m['task_family'] for m in meta}) != 1):
                raise ValueError('invalid matched material group')
            family, split = meta[0]['task_family'], meta[0]['split']
            if family not in families:
                raise ValueError('unknown family')
            if split == 'candidate_validation':
                dev.append(path)
                continue
            if split != 'candidate_train':
                raise ValueError('non-development split not permitted')
            index = families.index(family)
            for mode in MODES:
                values = load_gate(archive, mode)
                if values is None:
                    exclusions[('train', mode, family)] += 1
                    continue
                sums[mode][index] += values
                counts[mode][family] += 1
        if number % 500 == 0:
            print('CHANNEL_PROBE_TRAIN_READ', state, number, '/', len(files), flush=True)
    if len(dev) != len(families) * obs['development_groups_per_family']:
        raise ValueError('unexpected development group count')
    selections, rankings = {}, {}
    for mode in MODES:
        per_family = np.stack([sums[mode][i] / counts[mode][f] for i, f in enumerate(families)])
        for fi, family in enumerate(families):
            # Each training family contributes equally. Held-out labels, data and
            # the test family's train material are absent from feature selection.
            prototypes = np.delete(per_family, fi, axis=0).mean(axis=0).astype(np.float32)
            centered = prototypes - prototypes.mean(axis=0, keepdims=True)
            score = np.square(centered, dtype=np.float64).sum(axis=0)
            order = np.argsort(-score, kind='stable')
            rankings[f'{mode}__{family}'] = order[:max(SIZES)].astype(np.int32)
            for k in SIZES:
                selected = order[:k]
                variants = [('selected', 0, selected)]
                layer_counts = np.bincount(selected // CHANNELS, minlength=LAYERS)
                for draw in range(RANDOM_DRAWS):
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, MODES.index(mode), fi, k, draw]))
                    random_indices = np.concatenate([
                        rng.choice(np.arange(layer * CHANNELS, (layer + 1) * CHANNELS), int(n), replace=False)
                        for layer, n in enumerate(layer_counts) if n
                    ])
                    variants.append(('random_layer_matched', draw, random_indices))
                for kind, draw, indices in variants:
                    p = prototypes[:, indices]
                    p = unit_rows(p)
                    if p is None:
                        raise ValueError('selected prototype has zero norm')
                    selections[(mode, family, k, kind, draw)] = (indices, p)
    matrices = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    unavailable = Counter()
    predictions_path = partial / 'development_predictions.jsonl'
    with predictions_path.open('x', encoding='utf8', newline='\n') as out:
        for number, path in enumerate(dev, 1):
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive['metadata'].tobytes().decode('utf8'))
                family = meta[0]['task_family']
                result = {'pair_id': meta[0]['pair_id'], 'task_family': family,
                          'sample_ids': [m['sample_id'] for m in meta], 'predictions': {}}
                for mode in MODES:
                    values = load_gate(archive, mode)
                    if values is None:
                        exclusions[('development', mode, family)] += 1
                        continue
                    for k in SIZES:
                        for kind, draws in (('selected', 1), ('random_layer_matched', RANDOM_DRAWS)):
                            for draw in range(draws):
                                indices, prototypes = selections[(mode, family, k, kind, draw)]
                                candidate = unit_rows(values[:, indices])
                                key = (mode, family, k, kind, draw)
                                label = f'{mode}__{k}__{kind}__{draw}'
                                if candidate is None:
                                    unavailable[key] += 4
                                    result['predictions'][label] = None
                                    continue
                                predicted = np.argmax(candidate @ prototypes.T, axis=1)
                                for actual, prediction in enumerate(predicted):
                                    matrices[key][actual, int(prediction)] += 1
                                result['predictions'][label] = [OPS[int(x)] for x in predicted]
            out.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            if number % 100 == 0:
                print('CHANNEL_PROBE_DEVELOPMENT', state, number, '/', len(dev), flush=True)
    np.savez_compressed(partial / 'training_selected_channel_rankings.npz', **rankings)
    rows = []
    for mode in MODES:
        for k in SIZES:
            for kind, draws in (('selected', 1), ('random_layer_matched', RANDOM_DRAWS)):
                for draw in range(draws):
                    aggregate = np.zeros((4, 4), dtype=np.int64)
                    absent = 0
                    for family in families:
                        key = (mode, family, k, kind, draw)
                        aggregate += matrices[key]
                        absent += unavailable[key]
                        rows.append({'gradient': mode, 'k': k, 'selection': kind, 'draw': draw,
                                     'family': family, **matrix_stats(matrices[key], unavailable[key])})
                    rows.append({'gradient': mode, 'k': k, 'selection': kind, 'draw': draw,
                                 'family': 'ALL', **matrix_stats(aggregate, absent)})
    stability = []
    for mode in MODES:
        for k in SIZES:
            sets = [set(rankings[f'{mode}__{family}'][:k].tolist()) for family in families]
            overlaps = []
            for i in range(len(families)):
                for j in range(i + 1, len(families)):
                    overlaps.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
            frequency = Counter(c for s in sets for c in s)
            stable = [c for c, n in frequency.items() if n >= 4]
            stability.append({'gradient': mode, 'k': k, 'fold_pair_jaccard_median': float(np.median(overlaps)),
                              'channels_selected_in_four_or_more_folds': len(stable),
                              'stable_channel_counts_by_layer': np.bincount(np.asarray(stable, dtype=np.int64) // CHANNELS,
                                                                           minlength=LAYERS).tolist()})
    report = {'status': 'complete_exploratory', 'checkpoint': state, 'operations': list(OPS),
              'development_groups_total': len(dev), 'k_values': list(SIZES),
              'random_draws_per_fold': RANDOM_DRAWS, 'random_seed': SEED,
              'training_groups_by_mode_and_family': {m: dict(counts[m]) for m in MODES},
              'exclusions': [{'split': x[0], 'gradient': x[1], 'family': x[2], 'groups': count}
                             for x, count in sorted(exclusions.items())],
              'method': {'representation': 'signed per-channel teacher-forced gate derivatives, L2 normalized per sample',
                         'score': 'sum over operations of squared centered family-balanced class mean',
                         'selection': 'top k by score, fitting four training families only',
                         'classifier': 'cosine to four family-balanced training prototypes on selected channels',
                         'negative_control': 'three random selections matching top-k per-layer channel counts',
                         'holdout': 'each development family is excluded in full from its feature ranking and prototypes',
                         'span_filter': 'exclude whole material group if any of its four span gradients is missing or zero'},
              'results': rows, 'selection_stability': stability,
              'full_channel_baselines': [r for r in baseline['results'] if r['reference'] == 'held_out_family'],
              'source_classification_sha256': digest(baseline_path),
              'observation_config_sha256': digest(OBS_CONFIG), 'config_sha256': digest(CONFIG),
              'script_sha256': digest(Path(__file__)),
              'predictions_sha256': digest(predictions_path),
              'rankings_sha256': digest(partial / 'training_selected_channel_rankings.npz'),
              'updated_utc': datetime.now(timezone.utc).isoformat(),
              'limitations': ['Supervised offline gradient probe; function labels are used for feature selection.',
                  'Reference-answer teacher forcing is required, so this is not an inference-time router.',
                  'Channel gates measure local sensitivity, not individual weight gradients or exclusive neuron ownership.',
                  'Held-out families can still share output formats, instructions, answer vocabulary and dataset construction.',
                  'Whole and span use different complete-case material groups; compare within each mode.',
                  'Random controls are channel draws, not independent training seeds or model runs.',
                  'Selection stability across folds is descriptive: the folds overlap in training families.',
                  'No adapter update, downstream task quality or causality is established by this diagnostic.',
                  'Existing candidate labels and automatically selected spans need independent review.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CHANNEL_PROBE_COMPLETE', state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    choice = parser.parse_args().checkpoint
    states = ('base_initial_lora', 'shared_sft_step_0512') if choice == 'all' else (choice,)
    for checkpoint in states:
        run(checkpoint)
