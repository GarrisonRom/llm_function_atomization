#!/usr/bin/env python3
"""Find label-guided cores and nonredundant windows, with original-space audit."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_analysis_v0_1.json'


def stable(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode('utf8')).hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def normalize(v, threshold):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > threshold), np.squeeze(norm, axis=-1)


def spherical_kmeans(x, weights, k, iterations, threshold):
    if len(x) < k or k < 1:
        raise ValueError('invalid cluster count')
    centers = [x[0]]
    while len(centers) < k:
        closest = np.max(x @ np.asarray(centers).T, axis=1)
        centers.append(x[int(np.argmin(closest))])
    centers = np.asarray(centers, dtype=np.float32)
    for _ in range(iterations):
        assignment = np.argmax(x @ centers.T, axis=1)
        updated = []
        for j in range(k):
            mask = assignment == j
            if not mask.any():
                updated.append(centers[j])
                continue
            center = (x[mask] * weights[mask, None]).sum(axis=0)
            center, magnitude = normalize(center, threshold)
            updated.append(center if magnitude > threshold else centers[j])
        updated = np.asarray(updated, dtype=np.float32)
        if np.max(np.abs(updated - centers)) < 1e-6:
            centers = updated
            break
        centers = updated
    return centers, np.argmax(x @ centers.T, axis=1)


def overlap(a, b):
    return max(0, min(a['end'], b['end']) - max(a['start'], b['start']))


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    capture = ROOT / cfg['capture_directory']
    index_info = json.loads((out / 'index_summary.json').read_text(encoding='utf8'))
    if index_info.get('status') != 'indexed':
        raise ValueError('window index is not complete')
    status_path = out / 'analysis_status.json'
    if status_path.exists():
        raise FileExistsError('refusing to overwrite analysis status')
    write_json(status_path, {'status': 'running', 'phase': 'loading'})
    try:
        with gzip.open(out / 'span_index.jsonl.gz', 'rt', encoding='utf8') as inp:
            records = [json.loads(line) for line in inp]
        sketches = np.load(out / 'span_sketches.npy', mmap_mode='r', allow_pickle=False)
        if len(records) != index_info['span_count'] or sketches.shape != (len(records), cfg['sketch_dimensions']):
            raise ValueError('index and feature shape disagree')
        for i, item in enumerate(records):
            if item['index'] != i or item['end'] - item['start'] != item['length'] or not 5 <= item['length'] <= 15:
                raise ValueError('span index inconsistent')
        x = np.asarray(sketches, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('non-finite projected features')
        unit, norms = normalize(x, cfg['min_direction_norm'])
        usable = norms > cfg['min_direction_norm']
        labels = np.asarray([r['operation'] for r in records])
        group = np.asarray([r['group'] for r in records])
        sample = np.asarray([r['sample_id'] for r in records])
        operations = cfg['operations']
        discovery_groups, holdout_groups = set(), set()
        for op in operations:
            groups = sorted(set(group[labels == op]), key=lambda g: stable(cfg['partition_seed'], op, g))
            count = cfg['holdout_groups_per_operation']
            if len(groups) - count < cfg['minimum_distinct_samples_per_core']:
                raise ValueError('insufficient independent groups for ' + op)
            holdout_groups.update(groups[:count])
            discovery_groups.update(groups[count:])
        if discovery_groups & holdout_groups:
            raise ValueError('overlapping discovery/holdout context groups')
        is_discovery = np.asarray([g in discovery_groups for g in group])
        per_sample_counts = Counter(sample[is_discovery & usable])
        centers, center_info = [], []
        print('CLUSTER_START', len(records), 'candidates', flush=True)
        for op in operations:
            idx = np.flatnonzero((labels == op) & is_discovery & usable)
            groups = sorted(set(group[idx]))
            k = min(cfg['max_cores_per_operation'], max(1, len(groups) // 3))
            weights = np.asarray([1.0 / per_sample_counts[sample[i]] for i in idx], dtype=np.float32)
            cs, assigned = spherical_kmeans(unit[idx], weights, k, cfg['kmeans_iterations'], cfg['min_direction_norm'])
            for j, center in enumerate(cs):
                idx_cluster = idx[assigned == j]
                support = sorted(set(group[idx_cluster]))
                if len(support) < cfg['minimum_distinct_samples_per_core']:
                    continue
                centers.append(center)
                center_info.append({'operation': op, 'cluster': j, 'distinct_discovery_groups': len(support),
                                    'discovery_groups': support, 'candidate_windows': len(idx_cluster)})
            if not any(info['operation'] == op for info in center_info):
                raise ValueError('no sufficiently supported center for ' + op)
        centers = np.asarray(centers, dtype=np.float32)
        np.save(out / 'sketch_centers.npy', centers)
        similarities = unit @ centers.T
        class_scores = np.empty((len(records), len(operations)), dtype=np.float32)
        best_core = np.empty((len(records), len(operations)), dtype=np.int32)
        for j, op in enumerate(operations):
            core_indices = [k for k, c in enumerate(center_info) if c['operation'] == op]
            local_best = np.argmax(similarities[:, core_indices], axis=1)
            best_core[:, j] = np.asarray(core_indices)[local_best]
            class_scores[:, j] = similarities[np.arange(len(records)), best_core[:, j]]
        label_indices = np.asarray([operations.index(op) for op in labels])
        own = class_scores[np.arange(len(records)), label_indices]
        competitors = class_scores.copy()
        competitors[np.arange(len(records)), label_indices] = -np.inf
        other = competitors.max(axis=1)
        margin = own - other
        predicted = np.argmax(class_scores, axis=1)
        margin[~usable] = np.nan
        own[~usable] = np.nan
        other[~usable] = np.nan
        chosen = np.zeros(len(records), dtype=bool)
        for sid in sorted(set(sample)):
            idx = np.flatnonzero(sample == sid)
            ranked = sorted((int(i) for i in idx if usable[i] and margin[i] > 0), key=lambda i: (-float(margin[i]), -float(own[i]), i))
            selected = []
            for i in ranked:
                if all(overlap(records[i], records[j]) <= cfg['max_selected_overlap'] for j in selected):
                    selected.append(i)
                    chosen[i] = True
            if any(overlap(records[i], records[j]) > cfg['max_selected_overlap'] for p, i in enumerate(selected) for j in selected[p + 1:]):
                raise RuntimeError('selected overlap exceeds limit')
        print('CLUSTER_AND_SELECTION_COMPLETE', int(chosen.sum()), 'selected windows', flush=True)
        write_json(status_path, {'status': 'running', 'phase': 'original_parameter_audit', 'selected_spans': int(chosen.sum())})

        with gzip.open(out / 'span_scores.jsonl.gz.partial', 'wt', encoding='utf8', newline='\n') as dest:
            for i, item in enumerate(records):
                core_index = int(best_core[i, label_indices[i]])
                row = {'index': i, 'partition': 'discovery' if is_discovery[i] else 'holdout',
                       'usable': bool(usable[i]), 'sketch_norm': float(norms[i]),
                       'own_center': core_index, 'own_cosine': float(own[i]) if usable[i] else None,
                       'closest_other_cosine': float(other[i]) if usable[i] else None,
                       'margin': float(margin[i]) if usable[i] else None,
                       'positive_margin': bool(usable[i] and margin[i] > 0),
                       'nearest_function': operations[int(predicted[i])] if usable[i] else None,
                       'selected': bool(chosen[i])}
                dest.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        os.replace(out / 'span_scores.jsonl.gz.partial', out / 'span_scores.jsonl.gz')
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_directory'], local_files_only=True)
        coord = json.loads((capture / 'parameter_coordinates.json').read_text(encoding='utf8'))
        rep_ids = []
        for sid in sorted(set(sample)):
            idx = np.flatnonzero((sample == sid) & chosen)
            if len(idx):
                rep_ids.append(int(idx[np.argmax(margin[idx])]))
        raw_vectors, representatives = [], []
        for idx in rep_ids:
            item = records[idx]
            raw = np.load(ROOT / item['gradient_file'], mmap_mode='r', allow_pickle=False)
            vector = np.sum(raw[item['start']:item['end']], axis=0, dtype=np.float64)
            raw_norm = float(np.linalg.norm(vector))
            if not np.isfinite(raw_norm) or raw_norm <= cfg['min_direction_norm']:
                continue
            vector = (vector / raw_norm).astype(np.float32)
            meta = json.loads((ROOT / item['metadata_file']).read_text(encoding='utf8'))
            representatives.append({'index': idx, 'sample_id': item['sample_id'], 'operation': item['operation'],
                'step': item['step'], 'partition': 'discovery' if is_discovery[idx] else 'holdout',
                'start': item['start'], 'end': item['end'], 'length': item['length'],
                'margin_in_sketch': float(margin[idx]), 'raw_gradient_norm': raw_norm,
                'text': tokenizer.decode(meta['target_token_ids'][item['start']:item['end']], skip_special_tokens=False)})
            raw_vectors.append(vector)
        raw_vectors = np.asarray(raw_vectors, dtype=np.float32)
        write_json(out / 'representatives.json', {'items': representatives, 'description': 'highest positive-margin selected span per sample; text snippets are not semantic ground truth'})
        same_step_same, same_step_other, different_step = [], [], []
        errors = []
        for i, a in enumerate(representatives):
            for j in range(i + 1, len(representatives)):
                b = representatives[j]
                exact = float(np.dot(raw_vectors[i], raw_vectors[j]))
                approx = float(np.dot(unit[a['index']], unit[b['index']]))
                errors.append(abs(exact - approx))
                if a['step'] != b['step']:
                    different_step.append(exact)
                elif a['operation'] == b['operation']:
                    same_step_same.append(exact)
                else:
                    same_step_other.append(exact)
        describe = lambda values: {'pairs': len(values), 'mean': float(np.mean(values)) if values else None,
                                   'median': float(np.median(values)) if values else None}
        exact_audit = {'representatives': len(representatives), 'sketch_exact_cosine_absolute_error': describe(errors),
                       'same_step_same_function': describe(same_step_same), 'same_step_other_function': describe(same_step_other),
                       'different_step_all_pairs': describe(different_step),
                       'limitations': 'One label-guided representative per sample; pairwise results are dependent, exploratory and not accuracy or independent evidence.'}
        write_json(out / 'original_space_audit.json', exact_audit)

        grouped_reps = defaultdict(list)
        for i, item in enumerate(representatives):
            grouped_reps[(item['operation'], item['step'])].append(i)
        layer_groups = defaultdict(list)
        for item in coord['coordinates']:
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', item['name'])
            if not match:
                raise ValueError('unexpected LoRA parameter coordinate')
            layer_groups[int(match.group(1))].append(item)
        with (out / 'layer_statistics.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['operation', 'step', 'layer', 'samples', 'mean_fraction_of_squared_norm', 'within_function_layer_cosine', 'valid_pairs'])
            writer.writeheader()
            for (op, step), indices in sorted(grouped_reps.items()):
                for layer, blocks in sorted(layer_groups.items()):
                    sub = np.concatenate([raw_vectors[indices, b['start']:b['end']] for b in blocks], axis=1)
                    energy = np.square(sub, dtype=np.float64).sum(axis=1)
                    sub_norm, sub_size = normalize(sub, cfg['min_direction_norm'])
                    pairs = [float(sub_norm[a] @ sub_norm[b]) for a in range(len(indices)) for b in range(a + 1, len(indices)) if sub_size[a] > cfg['min_direction_norm'] and sub_size[b] > cfg['min_direction_norm']]
                    writer.writerow({'operation': op, 'step': step, 'layer': layer, 'samples': len(indices),
                                     'mean_fraction_of_squared_norm': float(energy.mean()),
                                     'within_function_layer_cosine': float(np.mean(pairs)) if pairs else '', 'valid_pairs': len(pairs)})
        with (out / 'top_parameter_coordinates.jsonl').open('w', encoding='utf8', newline='\n') as stream:
            for (op, step), indices in sorted(grouped_reps.items()):
                if len(indices) < cfg['minimum_distinct_samples_per_core']:
                    continue
                mean = np.mean(raw_vectors[indices], axis=0)
                n = min(20, len(mean))
                tops = np.argpartition(np.abs(mean), -n)[-n:]
                for absolute in tops[np.argsort(-np.abs(mean[tops]))]:
                    block = next(b for b in coord['coordinates'] if b['start'] <= absolute < b['end'])
                    relative = int(absolute - block['start'])
                    position = [int(v) for v in np.unravel_index(relative, block['shape'])]
                    values = raw_vectors[indices, absolute]
                    stream.write(json.dumps({'operation': op, 'step': step, 'parameter_name': block['name'],
                        'parameter_position': position, 'flat_coordinate': int(absolute),
                        'mean_signed_normalized_gradient': float(mean[absolute]), 'supporting_samples': len(indices),
                        'same_sign_fraction': float(np.mean(np.sign(values) == np.sign(mean[absolute])))}, ensure_ascii=False) + '\n')

        plot_indices = []
        for sid in sorted(set(sample)):
            idx = np.flatnonzero((sample == sid) & usable)
            if len(idx):
                count = min(len(idx), cfg['max_plot_points_per_sample'])
                plot_indices.extend(idx[np.linspace(0, len(idx) - 1, count, dtype=int)].tolist())
        plot_indices = np.asarray(plot_indices, dtype=int)
        train_indices = plot_indices[is_discovery[plot_indices]]
        mean = unit[train_indices].mean(axis=0)
        _, singular, basis = np.linalg.svd(unit[train_indices] - mean, full_matrices=False)
        projected = (unit[plot_indices] - mean) @ basis[:2].T
        variance = np.square(singular)
        explained = (variance[:2] / variance.sum()).tolist() if variance.sum() else [0, 0]
        colors = {'produce': '#4c78a8', 'judge': '#e45756', 'choose': '#54a24b', 'change': '#b279a2'}
        fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
        for op in operations:
            mask = labels[plot_indices] == op
            ax.scatter(projected[mask, 0], projected[mask, 1], s=8, alpha=.35, label=op.title(), c=colors[op], linewidths=0)
        ax.set(xlabel=f'PC1 ({explained[0] * 100:.1f}% of discovery variance)', ylabel=f'PC2 ({explained[1] * 100:.1f}% of discovery variance)', title='Exploratory SFT span gradients (CountSketch + PCA)')
        ax.legend(markerscale=2, frameon=False)
        ax.grid(alpha=.15)
        fig.savefig(out / 'span_gradient_pca.png', dpi=180)
        plt.close(fig)

        score_summary = {}
        for partition, mask in [('discovery', is_discovery), ('holdout', ~is_discovery)]:
            score_summary[partition] = {}
            for op in operations:
                part = mask & (labels == op) & usable
                score_summary[partition][op] = {'candidates': int(part.sum()), 'selected': int((part & chosen).sum()),
                    'positive_margin_fraction': float((margin[part] > 0).mean()) if part.any() else None,
                    'nearest_function_fraction': float((predicted[part] == label_indices[part]).mean()) if part.any() else None,
                    'unique_samples': len(set(sample[part]))}
        report = {'status': 'complete', 'all_candidates': len(records), 'usable_sketches': int(usable.sum()),
                  'selected': int(chosen.sum()), 'centers': center_info, 'score_summary': score_summary,
                  'partition_groups': {'discovery': sorted(discovery_groups), 'holdout': sorted(holdout_groups)},
                  'pca_discovery_variance_fraction': explained, 'original_space_audit': exact_audit,
                  'selection': 'positive own-center margin; greedy descending margin with at most 2 shared tokens per sample',
                  'training': 'cores use function labels of discovery samples and equally weight each sample; this is label-guided, not unsupervised',
                  'limits': ['Each sample labels all of its windows only weakly; selected spans are not verified cognitive operations.',
                             'Centroids and margins use approximate CountSketch, which can distort pairwise cosine.',
                             'Held-out context groups are few, and there is no independent semantic evaluation or evidence of downstream benefit.',
                             'Different training steps, tasks, formats, languages and sources are confounded; within-step comparisons have very few samples.',
                             'Q/V LoRA coordinates are not base-model neuron identities; raw per-token gradients remain available.'],
                  'finished_utc': datetime.now(timezone.utc).isoformat()}
        write_json(out / 'analysis_summary.json', report)
        write_json(status_path, report)
        print('OVERLAP_ANALYSIS_COMPLETE', json.dumps({'all_candidates': len(records), 'selected': int(chosen.sum()), 'representatives': len(representatives), 'exact_audit': exact_audit}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write_json(status_path, {'status': 'failed', 'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
