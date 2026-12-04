#!/usr/bin/env python3
"""Compare channel locations within a supervised offline gradient classifier.

Select the same number of channels from allowed layers using training families;
evaluate the held-out family and a layer-matched random-channel baseline. This
changes only the offline classifier inputs, never the model or its training.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import importlib.util
import json
import os

import numpy as np

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
OBS_CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
COMMON = ROOT / 'experiments/07_neuron_channel_gradient/probe_stable_gate_channels.py'
OPS = ('produce', 'judge', 'choose', 'change')
LAYERS, CHANNELS, DIM, K, DRAWS = 28, 6144, 28 * 6144, 256, 3
SEED = 20261120


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main(state):
    spec = importlib.util.spec_from_file_location('gate_probe_common', COMMON)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    obs = json.loads(OBS_CONFIG.read_text(encoding='utf8'))
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if state not in [x['name'] for x in obs['checkpoints']]:
        raise ValueError('unknown checkpoint')
    families = tuple(obs['families'])
    source = ROOT / obs['output_directory']
    files = sorted((source / 'shards' / state).glob('*.npz'))
    if len(files) != len(families) * (obs['train_groups_per_family'] + obs['development_groups_per_family']):
        raise ValueError('incomplete observations')
    previous_path = ROOT / cfg['run_directory'] / 'channel_feature_controls_v0_1' / state / 'summary.json'
    previous = json.loads(previous_path.read_text(encoding='utf8'))
    if previous.get('status') != 'complete_exploratory':
        raise ValueError('missing channel selection result')
    dest = ROOT / cfg['run_directory'] / 'gate_layer_ablation_v0_1' / state
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    sums = np.zeros((len(families), 4, DIM), dtype=np.float64)
    counts, excluded = Counter(), Counter()
    dev = []
    for number, path in enumerate(files, 1):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes().decode('utf8'))
            if (len(meta) != 4 or tuple(r['operation'] for r in meta) != OPS
                    or len({r['pair_id'] for r in meta}) != 1 or len({r['split'] for r in meta}) != 1
                    or len({r['task_family'] for r in meta}) != 1):
                raise ValueError('invalid matched material group')
            family = meta[0]['task_family']
            if family not in families:
                raise ValueError('unknown family')
            if meta[0]['split'] == 'candidate_validation':
                dev.append(path)
                continue
            if meta[0]['split'] != 'candidate_train':
                raise ValueError('non-development split forbidden')
            x = common.load_gate(archive, 'span')
            if x is None:
                excluded[('train', family)] += 1
                continue
            sums[families.index(family)] += x
            counts[family] += 1
        if number % 500 == 0:
            print('LAYER_ABLATION_TRAIN_READ', state, number, '/', len(files), flush=True)
    if len(dev) != 500:
        raise ValueError('incomplete development materials')
    family_means = np.stack([sums[i] / counts[f] for i, f in enumerate(families)])
    selections, layer_shares = {}, []
    for fi, family in enumerate(families):
        prototypes = np.delete(family_means, fi, axis=0).mean(axis=0).astype(np.float32)
        centered = prototypes - prototypes.mean(axis=0, keepdims=True)
        score = np.square(centered, dtype=np.float64).sum(axis=0)
        order = np.argsort(-score, kind='stable')
        layer = order // CHANNELS
        restrictions = {'top_any': np.ones(DIM, dtype=bool), 'top_without_last': layer != 27,
                        'top_last_only': layer == 27, 'top_first_half': layer < 14,
                        'top_second_half_without_last': (layer >= 14) & (layer < 27)}
        for vi, (variant, allowed) in enumerate(restrictions.items()):
            selected = order[allowed][:K]
            layer_counts = np.bincount(selected // CHANNELS, minlength=LAYERS)
            layer_shares.append({'family': family, 'variant': variant, 'counts': layer_counts.tolist()})
            choices = [('selected', 0, selected)]
            for draw in range(DRAWS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, fi, vi, draw]))
                random_indices = np.concatenate([
                    rng.choice(np.arange(j * CHANNELS, (j + 1) * CHANNELS), int(n), replace=False)
                    for j, n in enumerate(layer_counts) if n
                ])
                choices.append(('random_layer_matched', draw, random_indices))
            for kind, draw, indices in choices:
                p = common.unit_rows(prototypes[:, indices])
                if p is None:
                    raise ValueError('zero prototype')
                selections[(family, variant, kind, draw)] = (indices, p)
    matrices = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    missing = Counter()
    prediction_path = partial / 'development_predictions.jsonl'
    with prediction_path.open('x', encoding='utf8', newline='\n') as out:
        for number, path in enumerate(dev, 1):
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive['metadata'].tobytes().decode('utf8'))
                family = meta[0]['task_family']
                x = common.load_gate(archive, 'span')
                if x is None:
                    excluded[('development', family)] += 1
                    continue
                record = {'pair_id': meta[0]['pair_id'], 'task_family': family, 'predictions': {}}
                for variant in ('top_any', 'top_without_last', 'top_last_only', 'top_first_half', 'top_second_half_without_last'):
                    for kind, draws in (('selected', 1), ('random_layer_matched', DRAWS)):
                        for draw in range(draws):
                            key = (family, variant, kind, draw)
                            indices, p = selections[key]
                            input_x = common.unit_rows(x[:, indices])
                            name = f'{variant}__{kind}__{draw}'
                            if input_x is None:
                                missing[key] += 4
                                record['predictions'][name] = None
                                continue
                            pred = np.argmax(input_x @ p.T, axis=1)
                            for actual, predicted in enumerate(pred):
                                matrices[key][actual, int(predicted)] += 1
                            record['predictions'][name] = [OPS[int(i)] for i in pred]
            out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
            if number % 100 == 0:
                print('LAYER_ABLATION_DEVELOPMENT', state, number, '/', len(dev), flush=True)
    rows = []
    for variant in ('top_any', 'top_without_last', 'top_last_only', 'top_first_half', 'top_second_half_without_last'):
        for kind, draws in (('selected', 1), ('random_layer_matched', DRAWS)):
            for draw in range(draws):
                total = np.zeros((4, 4), dtype=np.int64)
                unscored = 0
                for family in families:
                    key = (family, variant, kind, draw)
                    total += matrices[key]
                    unscored += missing[key]
                    rows.append({'family': family, 'variant': variant, 'selection': kind, 'draw': draw,
                                 **common.matrix_stats(matrices[key], missing[key])})
                rows.append({'family': 'ALL', 'variant': variant, 'selection': kind, 'draw': draw,
                             **common.matrix_stats(total, unscored)})
    # The unrestricted top-256 model must reproduce the prior analysis exactly.
    for family in (*families, 'ALL'):
        old = next(r for r in previous['results'] if r['gradient'] == 'span' and r['family'] == family
                   and r['k'] == K and r['selection'] == 'selected')
        new = next(r for r in rows if r['family'] == family and r['variant'] == 'top_any'
                   and r['selection'] == 'selected')
        if old['matrix'] != new['matrix']:
            raise ValueError('prior top-channel predictions not reproduced for ' + family)
    report = {'status': 'complete_exploratory', 'checkpoint': state, 'gradient': 'span', 'k': K,
              'method': {'selection': 'between-operation mean score, fitting other four training families',
                         'variants': {'top_any': 'all 28 layers', 'top_without_last': 'layers 0-26',
                                      'top_last_only': 'layer 27 only', 'top_first_half': 'layers 0-13',
                                      'top_second_half_without_last': 'layers 14-26'},
                         'control': 'three random channel selections with same per-layer counts as selected',
                         'classifier': 'cosine to per-function training prototypes',
                         'holdout': 'each evaluation family excluded from ranking and prototypes'},
              'results': rows, 'selected_counts_by_layer': layer_shares,
              'training_groups': dict(counts),
              'excluded_groups': [{'split': k[0], 'family': k[1], 'groups': v} for k, v in sorted(excluded.items())],
              'prior_probe_sha256': digest(previous_path), 'common_script_sha256': digest(COMMON),
              'script_sha256': digest(Path(__file__)), 'predictions_sha256': digest(prediction_path),
              'limitations': ['These are offline classifier feature restrictions, not layer removal from the model.',
                  'Selection is supervised and uses operation-specific automatic span labels.',
                  'No retraining of the LLM, change to its parameters, downstream generation, or causal model intervention.',
                  'Task construction, output content, and instruction wording remain potential confounders.',
                  'The model may previously have trained on the held-out task family.',
                  'Span complete-case exclusions alter the family distribution; no final test is used.',
                  'Three random channel draws quantify only control selection variability.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('LAYER_ABLATION_COMPLETE', state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    choice = parser.parse_args().checkpoint
    for state in (('base_initial_lora', 'shared_sft_step_0512') if choice == 'all' else (choice,)):
        main(state)
