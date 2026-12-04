#!/usr/bin/env python3
"""Compare matched whole/span gradient sketches across functions and materials."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OBS = ROOT / 'configs/training/neuron_channel_gradient_v0_1.json'
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    a, b = a.astype(np.float64), b.astype(np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / den) if den else None


def main():
    obs = json.loads(OBS.read_text(encoding='utf8'))
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    data = ROOT / obs['output_directory']
    dest = ROOT / cfg['run_directory'] / 'multifunction_signal_pairs'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    all_stats, all_pairs, calibrations = [], [], {}
    for state in ('base_initial_lora', 'shared_sft_step_0512'):
        cal_path = data / 'analysis' / ('lora_' + state + '_final') / 'summary.json'
        cal = json.loads(cal_path.read_text(encoding='utf8'))['sketch_calibration']
        calibrations[state] = {k: cal[k]['global'] for k in ('whole', 'span')}
        by_pair, matched, location = {}, defaultdict(list), defaultdict(list)
        paths = sorted((data / 'shards' / state).glob('*.npz'))
        if len(paths) != 3000:
            raise ValueError('observation shards are incomplete')
        for ix, path in enumerate(paths, 1):
            with np.load(path, allow_pickle=False) as item:
                rows = json.loads(item['metadata'].tobytes().decode('utf8'))
                if rows[0]['split'] != 'candidate_validation':
                    continue
                whole = item['whole_global_sketch'].copy()
                span = item['span_global_sketch'].copy()
                qv = item['whole_qv_norm_sq'].copy()
            if len(rows) != 4 or tuple(r['operation'] for r in rows) != tuple(obs['operations']):
                raise ValueError('invalid paired tasks')
            views = {}
            for j, row in enumerate(rows):
                op = row['operation']
                views[op] = {'row': row, 'whole': whole[j], 'span': span[j]}
                key = (row['task_family'], row['source_dataset'], row['language'], op)
                matched[key].append((row['pair_id'], views[op]))
                norm_sq = qv[j].astype(np.float64)
                total = float(norm_sq.sum())
                if total <= 0 or not np.isfinite(total):
                    raise ValueError('invalid exact per-block norm')
                location[(op, row['task_family'])].append(norm_sq / total)
            if rows[0]['pair_id'] in by_pair:
                raise ValueError('duplicate material')
            by_pair[rows[0]['pair_id']] = views
        if len(by_pair) != 500:
            raise ValueError('unexpected development material count')
        stats = defaultdict(lambda: {'values': [], 'unavailable': 0})
        def add(kind, family, ops, a, b, aid, bid):
            for vector in ('whole', 'span'):
                value = cosine(a[vector], b[vector])
                key = (kind, family, ops, vector)
                bucket = stats[key]
                if value is None:
                    bucket['unavailable'] += 1
                else:
                    bucket['values'].append(value)
                all_pairs.append({'checkpoint': state, 'type': kind, 'family': family, 'operations': ops,
                                  'vector': vector, 'left_sample_id': aid, 'right_sample_id': bid, 'cosine': value})
        for pair, views in sorted(by_pair.items()):
            for op_a, op_b in combinations(obs['operations'], 2):
                a, b = views[op_a], views[op_b]
                add('same_material_different_operations', a['row']['task_family'], op_a + ':' + op_b,
                    a, b, a['row']['sample_id'], b['row']['sample_id'])
        for key, entries in sorted(matched.items()):
            family, source, lang, op = key
            entries.sort(key=lambda x: x[0])
            if len(entries) < 2:
                continue
            for i, (pair, a) in enumerate(entries):
                next_pair, b = entries[(i+1) % len(entries)]
                if pair == next_pair:
                    raise ValueError('material pairing failed')
                add('same_operation_different_material', family, op, a, b,
                    a['row']['sample_id'], b['row']['sample_id'])
        for (kind, family, operations, vector), bucket in sorted(stats.items()):
            values = bucket['values']
            all_stats.append({'checkpoint': state, 'type': kind, 'family': family, 'operations': operations,
                              'vector': vector, 'measured_pairs': len(values), 'unavailable_pairs': bucket['unavailable'],
                              'cosine_p10_median_p90': [float(x) for x in np.quantile(values, [.1, .5, .9])] if values else None})
        for (op, family), arrays in sorted(location.items()):
            x = np.stack(arrays)
            mean_layer = x.sum(axis=2).mean(axis=0)
            all_stats.append({'checkpoint': state, 'type': 'qv_layer_norm_share', 'family': family,
                              'operations': op, 'samples': len(x),
                              'mean_q_gradient_squared_share': float(x[:, :, 0].sum(axis=1).mean()),
                              'mean_v_gradient_squared_share': float(x[:, :, 1].sum(axis=1).mean()),
                              'mean_layer_gradient_squared_share': mean_layer.tolist()})
        print('MULTIFUNCTION_SIGNAL_CHECKPOINT_COMPLETE', state, 'materials', len(by_pair), flush=True)
    with (partial / 'pairs.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row in all_pairs:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'complete_exploratory', 'development_materials_per_checkpoint': 500,
              'checkpoints': ['base_initial_lora', 'shared_sft_step_0512'], 'statistics': all_stats,
              'sketch_calibration': calibrations, 'pairs_sha256': sha(partial / 'pairs.jsonl'),
              'observation_config_sha256': sha(OBS), 'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'limitations': ['Same-operation pairs match task family, source, and language; materials differ.',
                  'Cross-operation pairs share a material but differ in instruction, reference answer, format and sometimes task difficulty.',
                  'Source and material pairs are reused and should not be treated as independent observations.',
                  'Role spans use operation labels and automatic span annotations; they are not an unsupervised representation.',
                  'Missing or zero span gradients remain unavailable, not zero.',
                  'The two checkpoints differ in model state; these are not training trajectories or causal estimates.',
                  'Q/V layer norm fractions are parameterization-dependent, not capability or neuron-ownership fractions.',
                  'CountSketch cosine calibration uses a finite number of anchors.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('MULTIFUNCTION_SIGNAL_COMPLETE', len(all_pairs), 'pair measurements', flush=True)


if __name__ == '__main__':
    main()
