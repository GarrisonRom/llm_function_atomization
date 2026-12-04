#!/usr/bin/env python3
"""Describe observed signals inside label-free clusters at a fixed model state.

MLP gate derivatives are local sensitivity probes, not gradients of the base
model weights. Metadata is used here after clustering as an audit only.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
OBS_CONFIG = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def length_bin(n):
    return '01-08' if n <= 8 else '09-32' if n <= 32 else '33-128' if n <= 128 else '129+'


def classification_audit(rows):
    train = [r for r in rows if r['split'] == 'candidate_train']
    dev = [r for r in rows if r['split'] == 'candidate_validation']
    modes = {
        'operation_majority': ('operation',),
        'operation_and_length': ('operation', 'target_length_bin'),
        'operation_and_family': ('operation', 'task_family'),
        'operation_family_source_language_length': ('operation', 'task_family', 'source_dataset', 'language', 'target_length_bin'),
    }
    output = {}
    for name, fields in modes.items():
        groups = defaultdict(Counter)
        fallback = defaultdict(Counter)
        for row in train:
            groups[tuple(row[k] for k in fields)][row['cluster']] += 1
            fallback[row['operation']][row['cluster']] += 1
        counts, by_op = Counter(), defaultdict(Counter)
        for row in dev:
            key = tuple(row[k] for k in fields)
            available = key in groups
            values = groups[key] if available else fallback[row['operation']]
            prediction = min(values, key=lambda x: (-values[x], x))
            for counter in (counts, by_op[row['operation']]):
                counter['samples'] += 1
                counter['correct'] += int(prediction == row['cluster'])
                counter['unseen_key_fallback'] += int(not available)
        output[name] = {'fields': list(fields), 'samples': counts['samples'], 'correct': counts['correct'],
                        'accuracy': counts['correct'] / counts['samples'],
                        'unseen_key_fallback': counts['unseen_key_fallback'],
                        'by_operation': {op: {'samples': c['samples'], 'correct': c['correct'],
                                              'accuracy': c['correct'] / c['samples'],
                                              'unseen_key_fallback': c['unseen_key_fallback']}
                                         for op, c in sorted(by_op.items())}}
    return output


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    obs = json.loads(OBS_CONFIG.read_text(encoding='utf8'))
    cluster = ROOT / cfg['cluster_directory']
    assignment_path = cluster / f"assignments_k{cfg['cluster_k']}.jsonl"
    assignments = {}
    with assignment_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in assignments:
                raise ValueError('duplicate assignment')
            assignments[row['sample_id']] = row
    out = ROOT / cfg['run_directory'] / 'signal_analysis_initial'
    partial = out.with_name(out.name + '.partial')
    if out.exists() or partial.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True)
    paths = sorted((ROOT / obs['output_directory'] / 'shards/base_initial_lora').glob('*.npz'))
    if len(paths) != 3000:
        raise ValueError('unexpected shard count')
    rows = []
    profiles = {}
    grouped = defaultdict(lambda: {'loss': [], 'lora_norm': [], 'center_cosine': [], 'target_length': [],
                                   'q_share': [], 'layer_share_sum': np.zeros(28, dtype=np.float64),
                                   'gate_profile_sum': np.zeros(28 * 6144, dtype=np.float64),
                                   'zero_gate_samples': 0, 'families': Counter(), 'sources': Counter(),
                                   'languages': Counter()})
    for index, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes().decode('utf8'))
            qv = archive['whole_qv_norm_sq'].astype(np.float64)
            gate = archive['whole_gate'].astype(np.float32)
        if len(meta) != 4 or qv.shape != (4, 28, 2) or gate.shape != (4, 28, 6144):
            raise ValueError('unexpected shard shape: ' + str(path))
        for i, m in enumerate(meta):
            a = assignments.get(m['sample_id'])
            if a is None or any(a[key] != m[key] for key in ('pair_id', 'operation', 'task_family', 'source_dataset', 'language', 'split')):
                raise ValueError('unmatched observation and cluster assignment')
            square = float(qv[i].sum())
            if not np.isfinite(square) or square <= 0:
                raise ValueError('invalid LoRA gradient norm')
            abs_gate = np.abs(gate[i]).reshape(-1)
            gate_l1 = float(abs_gate.sum(dtype=np.float64))
            key = (m['split'], m['operation'], int(a['cluster']))
            group = grouped[key]
            group['loss'].append(float(m['loss']))
            group['lora_norm'].append(square ** 0.5)
            group['center_cosine'].append(float(a['cosine_to_center']))
            group['target_length'].append(int(m['target_tokens_including_eos']))
            group['q_share'].append(float(qv[i, :, 0].sum() / square))
            group['layer_share_sum'] += qv[i].sum(axis=1) / square
            if gate_l1:
                group['gate_profile_sum'] += abs_gate / gate_l1
            else:
                group['zero_gate_samples'] += 1
            group['families'][m['task_family']] += 1
            group['sources'][m['source_dataset']] += 1
            group['languages'][m['language']] += 1
            rows.append({'sample_id': m['sample_id'], 'pair_id': m['pair_id'], 'split': m['split'],
                         'operation': m['operation'], 'task_family': m['task_family'],
                         'source_dataset': m['source_dataset'], 'language': m['language'],
                         'target_length_bin': length_bin(m['target_tokens_including_eos']),
                         'target_tokens_including_eos': m['target_tokens_including_eos'],
                         'cluster': int(a['cluster']), 'reference_loss': float(m['loss']),
                         'lora_gradient_norm': square ** 0.5, 'q_squared_norm_share': float(qv[i, :, 0].sum() / square),
                         'cosine_to_cluster_center': float(a['cosine_to_center'])})
        if index % 500 == 0:
            print('CLUSTER_SIGNAL_ANALYSIS_PROGRESS', index, '/', len(paths), flush=True)
    if len(rows) != len(assignments) or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('incomplete sample coverage')
    summaries = []
    for key, value in sorted(grouped.items()):
        n = len(value['loss'])
        name = '__'.join([key[0], key[1], str(key[2])])
        valid_gate = n - value['zero_gate_samples']
        profile = value['gate_profile_sum'] / valid_gate if valid_gate else np.zeros(28 * 6144)
        profiles[name] = profile.astype(np.float32).reshape(28, 6144)
        top = np.argpartition(profile, -20)[-20:]
        top = sorted(top.tolist(), key=lambda j: (-profile[j], j))
        def q(values):
            return [float(x) for x in np.quantile(values, [.1, .5, .9])]
        summaries.append({'split': key[0], 'operation': key[1], 'cluster': key[2], 'samples': n,
                          'caution_small_group': n < 30, 'reference_loss_p10_median_p90': q(value['loss']),
                          'lora_norm_p10_median_p90': q(value['lora_norm']),
                          'cluster_center_cosine_p10_median_p90': q(value['center_cosine']),
                          'target_tokens_p10_median_p90': q(value['target_length']),
                          'q_squared_norm_share_p10_median_p90': q(value['q_share']),
                          'mean_per_sample_layer_squared_norm_share': (value['layer_share_sum'] / n).tolist(),
                          'family_counts': dict(value['families']), 'source_counts': dict(value['sources']),
                          'language_counts': dict(value['languages']), 'zero_gate_samples': value['zero_gate_samples'],
                          'top_20_gate_channels_by_mean_normalized_abs_sensitivity': [
                              {'layer': j // 6144, 'channel': j % 6144, 'mean_share': float(profile[j])} for j in top]})
    overlaps = []
    top_count = int(np.ceil(28 * 6144 * .01))
    for split in ('candidate_train', 'candidate_validation'):
        for op in cfg['operations']:
            selected = [r for r in summaries if r['split'] == split and r['operation'] == op and r['samples'] >= 30]
            for left, right in combinations(selected, 2):
                a = profiles[f"{split}__{op}__{left['cluster']}"].reshape(-1)
                b = profiles[f"{split}__{op}__{right['cluster']}"].reshape(-1)
                aa = set(np.argpartition(a, -top_count)[-top_count:].tolist())
                bb = set(np.argpartition(b, -top_count)[-top_count:].tolist())
                overlaps.append({'split': split, 'operation': op, 'clusters': [left['cluster'], right['cluster']],
                                 'samples': [left['samples'], right['samples']], 'top_fraction': .01,
                                 'intersection': len(aa & bb), 'jaccard': len(aa & bb) / len(aa | bb)})
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row in sorted(rows, key=lambda r: r['sample_id']):
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    with (partial / 'channel_profiles.npz').open('xb') as stream:
        np.savez_compressed(stream, **profiles)
    report = {'status': 'complete_exploratory', 'samples': len(rows), 'groups': summaries,
              'metadata_majority_classification': classification_audit(rows),
              'channel_top_one_percent_overlap': overlaps,
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'assignment_sha256': sha(assignment_path), 'observation_config_sha256': sha(OBS_CONFIG),
              'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'channel_profiles_sha256': sha(partial / 'channel_profiles.npz'),
              'updated_utc': datetime.now(timezone.utc).isoformat(),
              'limitations': cfg['limitations'] + [
                  'Audit uses functionality and metadata only after unsupervised cluster fitting.',
                  'Metadata majority accuracy is descriptive predictability, not causal attribution.',
                  'Each gate is a local intervention multiplier on one MLP channel, not a trained neuron parameter.',
                  'Per-group channel profiles are affected by group size, reference answer and input templates.',
                  'Low-count groups and unreviewed candidates must not be interpreted as robust features.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, out)
    print('CLUSTER_SIGNAL_ANALYSIS_COMPLETE', json.dumps(report['metadata_majority_classification'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
