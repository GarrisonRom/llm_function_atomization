#!/usr/bin/env python3
"""Estimate paired Skill-by-adapter interactions on explicit candidate metrics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_comparer():
    path = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/compare_candidate_responses.py'
    spec = importlib.util.spec_from_file_location('matched_candidate_comparer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def percentile(values, p):
    index = (len(values) - 1) * p
    low, high = int(index), min(int(index) + 1, len(values) - 1)
    return values[low] + (index - low) * (values[high] - values[low])


def summarize(items, seed, modes, repetitions=500):
    counts = Counter()
    groups = defaultdict(lambda: [0, 0])
    measured_groups = defaultdict(lambda: [0, 0])
    for group, values in items:
        counts['total'] += 1
        for mode in modes:
            v = values[mode]
            if v is None:
                counts[mode + '_unavailable'] += 1
            elif not isinstance(v, bool):
                raise ValueError('metric must be boolean or unavailable')
            counts[mode + '_confirmed'] += int(v is True)
        y = {mode: int(values[mode] is True) for mode in modes}
        interaction = (y['sft_skill'] - y['sft']) - (y['skill'] - y['base'])
        groups[group][0] += interaction
        groups[group][1] += 1
        if all(values[mode] is not None for mode in ('base', 'skill', 'sft', 'sft_skill')):
            counts['all_four_measured'] += 1
            measured_groups[group][0] += interaction
            measured_groups[group][1] += 1
    total = counts['total']
    rates = {mode: counts[mode + '_confirmed'] / total for mode in modes}
    point = (rates['sft_skill'] - rates['sft']) - (rates['skill'] - rates['base'])

    def interval(cluster_values, derived_seed):
        if len(cluster_values) < 2:
            return None
        clusters = list(cluster_values.values())
        rng = random.Random(derived_seed)
        estimates = []
        for _ in range(repetitions):
            sample = rng.choices(clusters, k=len(clusters))
            estimates.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
        estimates.sort()
        return [percentile(estimates, .025), percentile(estimates, .975)]

    measured_denominator = sum(x[1] for x in measured_groups.values())
    return {'n': total, 'source_clusters': len(groups), 'confirmed_reference_match_rates_all_rows': rates,
            'unavailable_by_condition': {mode: counts[mode + '_unavailable'] for mode in modes},
            'skill_gain_base_confirmed_rate': rates['skill'] - rates['base'],
            'skill_gain_sft_confirmed_rate': rates['sft_skill'] - rates['sft'],
            'interaction_on_confirmed_match_rate': point,
            'interaction_cluster_bootstrap_95pct_interval': interval(groups, seed),
            'all_four_measured_n': counts['all_four_measured'],
            'all_four_measured_interaction': (sum(x[0] for x in measured_groups.values()) / measured_denominator
                                               if measured_denominator else None),
            'all_four_measured_cluster_bootstrap_95pct_interval': interval(measured_groups, seed + 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--core-only', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    comparer = load_comparer()
    modes = ('base', 'skill', 'sft', 'sft_skill')
    summaries, rows = {}, {}
    for mode in modes:
        summaries[mode], rows[mode] = comparer.read_run(run / 'evaluation_reworded_v0_1' / mode)
    ref = summaries['base']['references_sha256']
    evaluator = summaries['base']['evaluator_sha256']
    ids = sorted(rows['base'])
    if len(ids) != 2600:
        raise ValueError('unexpected paired sample count')
    for mode in modes:
        if (summaries[mode]['references_sha256'] != ref or summaries[mode]['evaluator_sha256'] != evaluator
                or set(rows[mode]) != set(ids)):
            raise ValueError('conditions differ in reference, evaluator or sample IDs: ' + mode)
    base = [rows['base'][key] for key in ids]
    clusters = comparer.roots(base)
    strata = defaultdict(list)
    fields = ('pair_id', 'split', 'task_family', 'operation', 'source_dataset', 'language', 'material_sha256')
    for sample, cluster in zip(ids, clusters, strict=True):
        item = rows['base'][sample]
        for mode in modes:
            other = rows[mode][sample]
            if (any(item.get(key) != other.get(key) for key in fields)
                    or sorted(item['group_keys']) != sorted(other['group_keys'])
                    or set(item['metrics']) != set(other['metrics'])):
                raise ValueError('condition metadata or metric mismatch: ' + sample)
        for metric in item['metrics']:
            values = {mode: rows[mode][sample]['metrics'][metric] for mode in modes}
            keys = (item['operation'], item['task_family'], metric)
            strata[keys].append((cluster, values))
            fine = (item['operation'], item['task_family'], item['source_dataset'], item['language'], metric)
            strata[fine].append((cluster, values))
    dest = run / 'interaction_analysis_reworded_v0_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    results = []
    for key, items in sorted(strata.items()):
        seed = int(hashlib.sha256(json.dumps(key, ensure_ascii=True).encode()).hexdigest()[:16], 16)
        results.append({'keys': list(key), **summarize(items, seed, modes)})
    costs = {}
    for mode in modes:
        path = run / 'generation_reworded_v0_1' / mode / 'result.json'
        value = json.loads(path.read_text(encoding='utf8'))
        if value.get('status') != 'complete' or value['prediction_sha256'] != sha(path.parent / 'predictions.jsonl'):
            raise ValueError('generation result is incomplete or altered: ' + mode)
        costs[mode] = {key: value[key] for key in ('counts', 'generation_seconds_batched',
                       'elapsed_including_load_seconds', 'peak_allocated_gib', 'peak_reserved_gib')}
    report = {'status': 'exploratory_candidate_interaction_complete', 'samples': len(ids), 'conditions': list(modes),
              'definition': '(SFT+Skill minus SFT) minus (Base+Skill minus Base)',
              'confirmed_match_rule': 'True counts as a confirmed reference match; False and unavailable are not confirmed. Unknown is reported separately.',
              'stratification': 'operation, family, metric; also source and language',
              'cluster_definition': 'connected components of known source groups and exact material hashes',
              'bootstrap_replicates': 500, 'reference_sha256': ref, 'evaluator_sha256': evaluator,
              'config_sha256': sha(CONFIG), 'rewording_sha256': sha(ROOT / 'configs/data/functional_skill_rewording_v0_1.json'),
              'script_sha256': sha(Path(__file__)), 'costs': costs,
              'summaries': results,
              'limitations': cfg['limitations'] + ['Interaction on confirmed matches includes output parseability and is not a semantic causal mediation effect.',
                  'The all-four-measured estimate conditions on output measurability and may be selection-biased.',
                  'Bootstrap uncertainty concerns these source clusters for fixed models, not training-seed variability.',
                  'Neither high reference agreement nor successful checks establish evidence or reasoning correctness.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('INTERACTION_COMPLETE', len(ids), 'strata', len(results), flush=True)


if __name__ == '__main__':
    main()
