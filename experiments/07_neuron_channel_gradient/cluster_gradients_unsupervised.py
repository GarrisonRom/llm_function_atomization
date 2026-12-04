#!/usr/bin/env python3
"""Cluster LoRA gradient sketches without function labels; audit afterwards."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/unsupervised_gradient_clusters_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def spherical_kmeans(train, clusters, seed, iterations, tolerance):
    # Unit-norm data; kmeans++ probabilities use squared Euclidean distance
    # between unit vectors, so initial centers are chosen without metadata.
    rng = np.random.default_rng(seed)
    centers = [train[int(rng.integers(len(train)))].copy()]
    for _ in range(1, clusters):
        similarities = np.max(train @ np.stack(centers).T, axis=1)
        distances = np.maximum(0., 2. - 2. * similarities).astype(np.float64)
        if distances.sum() <= 1e-15:
            raise ValueError('cannot initialize distinct cluster directions')
        centers.append(train[int(rng.choice(len(train), p=distances / distances.sum()))].copy())
    centers = np.stack(centers).astype(np.float32)
    previous = None
    history = []
    for step in range(iterations):
        scores = train @ centers.T
        labels = np.argmax(scores, axis=1)
        changed = 1.0 if previous is None else float(np.mean(labels != previous))
        new = np.zeros_like(centers)
        empty = []
        for c in range(clusters):
            selected = labels == c
            if selected.any():
                v = train[selected].sum(axis=0, dtype=np.float64).astype(np.float32)
                norm = np.linalg.norm(v)
                if norm <= 1e-20 or not np.isfinite(norm):
                    raise ValueError('zero cluster center')
                new[c] = v / norm
            else:
                empty.append(c)
        if empty:
            # Reinitialize empty centers to different least-represented examples.
            worst = np.argsort(scores.max(axis=1), kind='stable')
            for c, index in zip(empty, worst, strict=False):
                new[c] = train[index]
        history.append({'iteration': step + 1, 'fraction_assignments_changed': changed,
                        'mean_cosine_to_assigned_center_before_update': float(scores.max(axis=1).mean()),
                        'empty_clusters': empty})
        centers = new
        previous = labels
        if step and changed <= tolerance and not empty:
            break
    return centers, history


def contingency(predicted, labels, ordered=None):
    values = ordered or sorted(set(labels))
    table = np.zeros((int(np.max(predicted)) + 1, len(values)), dtype=np.int64)
    index = {value: i for i, value in enumerate(values)}
    for cluster, label in zip(predicted, labels, strict=True):
        table[int(cluster), index[label]] += 1
    return table, values


def metrics(table):
    n = int(table.sum())
    if n == 0:
        return {'nmi': None, 'ari': None}
    p = table.astype(np.float64) / n
    r, c = p.sum(axis=1), p.sum(axis=0)
    denom = r[:, None] * c[None, :]
    valid = p > 0
    mutual = float((p[valid] * np.log(p[valid] / denom[valid])).sum())
    hr = float(-(r[r > 0] * np.log(r[r > 0])).sum())
    hc = float(-(c[c > 0] * np.log(c[c > 0])).sum())
    nmi = 2 * mutual / (hr + hc) if hr + hc > 0 else 1.
    def pairs(x):
        x = np.asarray(x, dtype=np.float64)
        return (x * (x - 1.) / 2.).sum()
    total_pairs = n * (n - 1.) / 2.
    a, b = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = a * b / total_pairs if total_pairs else 0.
    maximum = (a + b) / 2.
    ari = (pairs(table) - expected) / (maximum - expected) if maximum != expected else 1.
    return {'nmi': nmi, 'ari': float(ari)}


def metric_report(clusters, metadata, repetitions, seed):
    length = lambda n: '01-08' if n <= 8 else '09-32' if n <= 32 else '33-128' if n <= 128 else '129+'
    fields = {'function': [r['operation'] for r in metadata],
              'task_family': [r['task_family'] for r in metadata],
              'source': [r['source_dataset'] for r in metadata],
              'language': [r['language'] for r in metadata],
              'target_length_bin': [length(r['target_tokens_including_eos']) for r in metadata]}
    result = {}
    for name, labels in fields.items():
        table, values = contingency(clusters, labels, list(OPS) if name == 'function' else None)
        result[name] = {'label_names': values, 'cluster_by_label': table.tolist(), **metrics(table)}
    # Baseline for function-label association: shuffle labels within each
    # four-view material, keeping the clustered gradient vectors fixed.
    groups = {}
    for i, row in enumerate(metadata):
        groups.setdefault(row['pair_id'], []).append(i)
    if any(len(indices) != 4 for indices in groups.values()):
        raise ValueError('matched material does not have four tasks')
    labels = np.asarray(fields['function'])
    rng = np.random.default_rng(seed)
    permuted_nmi = []
    for _ in range(repetitions):
        changed = labels.copy()
        for indices in groups.values():
            changed[indices] = rng.permutation(changed[indices])
        table, _ = contingency(clusters, changed.tolist(), list(OPS))
        permuted_nmi.append(metrics(table)['nmi'])
    result['function']['within_material_permutation_nmi_p95'] = float(np.quantile(permuted_nmi, .95))
    return result


def load_features(root, checkpoint, expected):
    paths = sorted((root / 'shards' / checkpoint).glob('*.npz'))
    if len(paths) != expected:
        raise ValueError(f'incomplete input: {len(paths)} vs {expected}')
    features = {'candidate_train': [], 'candidate_validation': []}
    metadata = {'candidate_train': [], 'candidate_validation': []}
    for i, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as archive:
            rows = json.loads(archive['metadata'].tobytes().decode('utf8'))
            if len(rows) != 4 or tuple(x['operation'] for x in rows) != OPS:
                raise ValueError('invalid four-view group')
            split = rows[0]['split']
            if split not in features or any(x['pair_id'] != rows[0]['pair_id'] or x['split'] != split for x in rows):
                raise ValueError('mismatched group')
            x = archive['whole_global_sketch'].copy().astype(np.float32)
            if x.shape != (4, 4096) or not np.isfinite(x).all():
                raise ValueError('invalid LoRA sketch')
            norms = np.linalg.norm(x, axis=1)
            if np.any(norms <= 1e-20):
                raise ValueError('zero gradient: do not impute')
            features[split].append(x / norms[:, None])
            metadata[split].extend(rows)
        if i % 500 == 0:
            print('UNSUPERVISED_READ', checkpoint, i, '/', len(paths), flush=True)
    return {k: np.concatenate(v, axis=0) for k, v in features.items()}, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.checkpoint not in cfg['checkpoints']:
        raise ValueError('unknown checkpoint')
    observation = json.loads((ROOT / cfg['source_observation_config']).read_text(encoding='utf8'))
    root = ROOT / observation['output_directory']
    calibration_file = root / 'analysis' / ('lora_' + args.checkpoint + '_final') / 'summary.json'
    cal = json.loads(calibration_file.read_text(encoding='utf8'))['sketch_calibration']['whole']['global']
    if cal['status'] != 'p95_at_most_0.05':
        raise ValueError('global sketch calibration does not meet threshold')
    dest = ROOT / cfg['output_directory'] / args.checkpoint
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    expected = len(observation['families']) * (observation['train_groups_per_family'] + observation['development_groups_per_family'])
    x, meta = load_features(root, args.checkpoint, expected)
    if len(x['candidate_train']) != 10000 or len(x['candidate_validation']) != 2000:
        raise ValueError('unexpected train/development feature count')
    summary = []
    for k in cfg['cluster_counts']:
        centers, history = spherical_kmeans(x['candidate_train'], k, cfg['seed'],
                                            cfg['max_iterations'], cfg['convergence_fraction'])
        np.save(partial / f'centers_k{k}.npy', centers, allow_pickle=False)
        item = {'k': k, 'fit_iterations': len(history), 'fit_history': history, 'splits': {}}
        with (partial / f'assignments_k{k}.jsonl').open('x', encoding='utf8') as stream:
            for split in ('candidate_train', 'candidate_validation'):
                scores = x[split] @ centers.T
                labels = np.argmax(scores, axis=1)
                counts = np.bincount(labels, minlength=k)
                # Function labels and other metadata are first used below,
                # strictly after unsupervised center fitting.
                audit = metric_report(labels, meta[split], cfg['permutation_repetitions'], cfg['seed'])
                item['splits'][split] = {'samples': len(labels), 'cluster_counts': counts.tolist(),
                                         'mean_max_cosine': float(scores.max(axis=1).mean()), 'audit': audit}
                for row, assignment, score in zip(meta[split], labels, scores.max(axis=1), strict=True):
                    stream.write(json.dumps({'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'split': split,
                        'cluster': int(assignment), 'cosine_to_center': float(score), 'operation': row['operation'],
                        'task_family': row['task_family'], 'source_dataset': row['source_dataset'],
                        'language': row['language'], 'target_tokens_including_eos': row['target_tokens_including_eos']},
                        ensure_ascii=False, separators=(',', ':')) + '\n')
        summary.append(item)
        print('UNSUPERVISED_K_COMPLETE', args.checkpoint, k,
              json.dumps({s: {'counts': item['splits'][s]['cluster_counts'],
                              'function_nmi': item['splits'][s]['audit']['function']['nmi'],
                              'family_nmi': item['splits'][s]['audit']['task_family']['nmi']}
                          for s in item['splits']}), flush=True)
    report = {'status': 'complete_exploratory', 'checkpoint': args.checkpoint,
              'method': 'spherical k-means on L2-normalized 4096-dimensional CountSketch of whole-answer Q+V LoRA SFT gradients',
              'fit_input': 'training gradient vectors only; function, family, source, language and length labels excluded',
              'audit_labels': 'function, task family, source, language and target length used only after cluster fitting',
              'train_samples': len(x['candidate_train']), 'development_samples': len(x['candidate_validation']),
              'sketch_calibration': cal, 'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'observation_provenance_sha256': sha(root / 'provenance.json'), 'results': summary,
              'limitations': ['This grouping is label-free; the gradients themselves use supervised reference targets.',
                 'CountSketch approximates full LoRA gradients and finite-anchor calibration cannot guarantee each sample.',
                 'Cluster count and kmeans initialization influence groups; one fixed initialization is used for each k.',
                 'The held-out materials use the same five known task families and partly shared templates.',
                 'Association with operation does not exclude family, output format, label words or other confounds.',
                 'Cluster/operation labels are audited after fitting; cluster numbers have no intrinsic operation meaning.',
                 'An unsupervised grouping does not itself demonstrate better fine-tuning or generalization.'],
              'updated_utc': datetime.now(timezone.utc).isoformat()}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('UNSUPERVISED_COMPLETE', str(dest), flush=True)


if __name__ == '__main__':
    main()
