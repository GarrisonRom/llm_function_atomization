#!/usr/bin/env python3
"""Discover anonymous span-gradient clusters without labels or text.

Inputs: numerical sketches, the label-free index, and anonymous bag metadata.
This module never reads the source index, operation labels, or response text.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/unlabeled_span_mil_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, obj):
    tmp = path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def normalize(x):
    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x/norms.clamp_min(1e-20), norms[:, 0]


def fit_centers(x, weights, k, seed, max_iterations, tolerance):
    if x.shape[0] < k or not bool(torch.isfinite(x).all()) or not bool((weights > 0).all()):
        raise ValueError('invalid clustering inputs')
    generator = torch.Generator(device='cuda').manual_seed(seed)
    chosen = [int(torch.multinomial(weights, 1, generator=generator).item())]
    for _ in range(1, k):
        similarity = (x @ x[chosen].T).max(dim=1).values
        probability = weights*(1-similarity).clamp_min(0)
        probability[chosen] = 0
        if float(probability.sum()) <= 1e-12:
            raise ValueError('insufficient distinct gradient directions for this k')
        chosen.append(int(torch.multinomial(probability, 1, generator=generator).item()))
    centers = x[chosen].clone()
    previous = None
    history = []
    for iteration in range(max_iterations):
        similarity = x @ centers.T
        assigned = similarity.argmax(dim=1)
        counts = torch.bincount(assigned, minlength=k)
        if bool((counts == 0).any()):
            raise ValueError('empty cluster; refusing to silently fabricate a center')
        changed = 1.0 if previous is None else float((assigned != previous).float().mean())
        totals = torch.zeros((k, x.shape[1]), device=x.device, dtype=x.dtype)
        totals.index_add_(0, assigned, x*weights[:, None])
        updated, norm = normalize(totals)
        if bool((norm < 1e-12).any()) or not bool(torch.isfinite(updated).all()):
            raise ValueError('zero or invalid cluster centroid')
        objective = float((weights*similarity.gather(1, assigned[:, None])[:, 0]).sum()/weights.sum())
        history.append({'iteration': iteration+1, 'fraction_changed_windows': changed,
                        'weighted_mean_cosine_before_update': objective})
        centers = updated
        previous = assigned
        if iteration and changed < tolerance:
            break
    return centers, history


def cluster_report(assign, own, bag_index, bags, k):
    output = {}
    for c in range(k):
        ix = np.flatnonzero(assign == c)
        unique_bags = np.unique(bag_index[ix])
        output[str(c)] = {'windows': int(len(ix)), 'answers': int(len(unique_bags)),
                          'material_groups': len({bags[int(b)]['group_hash'] for b in unique_bags}),
                          'mean_cosine_per_window': float(np.mean(own[ix])) if len(ix) else None,
                          'answer_splits': dict(Counter(bags[int(b)]['split'] for b in unique_bags)),
                          'answer_steps': dict(Counter(str(bags[int(b)]['step']) for b in unique_bags))}
    return output


def representatives(assign, own, margin, bag_index, starts, ends, bags, limit):
    """Nearest-core examples with answer diversity and <=2 token overlap."""
    chosen = []
    chosen_by_bag = defaultdict(list)
    used_bag_cluster = set()
    counts = Counter()
    indices = np.flatnonzero(np.asarray([bags[int(b)]['split']=='discovery' for b in bag_index]) & (assign >= 0))
    # Primary key is higher core similarity, then larger margin, then index.
    ranked = indices[np.lexsort((indices, -margin[indices], -own[indices]))]
    for raw in ranked:
        i = int(raw)
        cluster = int(assign[i])
        bag = int(bag_index[i])
        if counts[cluster] >= limit or (cluster, bag) in used_bag_cluster:
            continue
        if any(max(0, min(int(ends[i]), end)-max(int(starts[i]), start)) > 2
               for start, end in chosen_by_bag[bag]):
            continue
        chosen.append({'span_index': i, 'bag_id': bag, 'anonymous_cluster': cluster,
                       'start': int(starts[i]), 'end': int(ends[i]),
                       'core_cosine_in_sketch': float(own[i]), 'margin_to_other_cores_in_sketch': float(margin[i])})
        chosen_by_bag[bag].append((int(starts[i]), int(ends[i])))
        used_bag_cluster.add((cluster, bag))
        counts[cluster] += 1
    return chosen


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    output = ROOT/cfg['output_directory']
    out = output/'unlabeled_structure'
    if out.exists():
        raise FileExistsError('refusing to overwrite '+str(out))
    if cfg['gpu_max_memory_fraction'] > .4 or cfg['disk_min_remaining_gib'] < 35:
        raise ValueError('resource settings exceed the agreed limits')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg['gpu_min_free_gib']*1024**3:
        raise RuntimeError('insufficient GPU memory')
    if shutil.disk_usage(output).free < cfg['disk_min_remaining_gib']*1024**3:
        raise RuntimeError('insufficient disk reserve')
    prov = json.loads((output/'blind_index_provenance.json').read_text(encoding='utf8'))
    if (prov['status'] != 'blind_index_complete' or prov['configuration_sha256'] != sha(CONFIG) or
            prov['blind_index_sha256'] != sha(output/'blind_span_index.npz') or
            prov['blind_bags_sha256'] != sha(output/'blind_bags.json')):
        raise ValueError('anonymous index provenance mismatch')
    sketch_path = ROOT/cfg['analysis_directory']/'span_sketches.npy'
    if prov['sketch_sha256'] != sha(sketch_path):
        raise ValueError('source sketches changed')
    bags = json.loads((output/'blind_bags.json').read_text(encoding='utf8'))['bags']
    if any(set(b) != {'bag_id','answer_hash','group_hash','split','step','span_count','target_tokens_excluding_eos'} for b in bags):
        raise ValueError('blind bag metadata contains unexpected fields')
    with np.load(output/'blind_span_index.npz', allow_pickle=False) as a:
        if set(a.files) != {'bag_index','start','end'}:
            raise ValueError('blind span index contains unexpected fields')
        bag_index, starts, ends = [a[x].copy() for x in ('bag_index','start','end')]
    if len(bag_index) != cfg['expected_spans'] or len(bags) != cfg['expected_answers']:
        raise ValueError('blind index dimensions differ')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    out.mkdir()
    status = out/'status.json'
    started = time.monotonic()
    atomic(status, {'status': 'loading_label_free_features'})
    try:
        sketches = np.load(sketch_path, mmap_mode='r', allow_pickle=False)
        if sketches.shape != (cfg['expected_spans'], cfg['sketch_dimensions']):
            raise ValueError('sketch dimensions differ')
        features = torch.tensor(np.asarray(sketches), dtype=torch.float32, device='cuda')
        if not bool(torch.isfinite(features).all()):
            raise ValueError('nonfinite projected gradient')
        features, norms = normalize(features)
        valid = norms > 1e-20
        valid_np = valid.cpu().numpy()
        splits = np.asarray([bags[int(b)]['split'] for b in bag_index])
        fit_np = valid_np & (splits == 'discovery')
        fit = torch.from_numpy(fit_np).to('cuda')
        if int(fit_np.sum()) < 100:
            raise ValueError('too few unlabeled discovery windows')
        per_answer_counts = np.bincount(bag_index[fit_np], minlength=len(bags))
        if any(per_answer_counts[b['bag_id']] == 0 for b in bags if b['split'] == 'discovery'):
            raise ValueError('a discovery answer has no usable direction')
        weights_np = (1.0/per_answer_counts[bag_index[fit_np]]).astype(np.float32)
        weights = torch.from_numpy(weights_np).to('cuda')
        x = features[fit]
        all_results = []
        primary_centers = None
        primary_assignment = None
        second_centers = None
        for setting in cfg['cluster_settings']:
            k, seed = int(setting['k']), int(setting['seed'])
            atomic(status, {'status': 'clustering', 'k': k, 'seed': seed,
                            'completed_settings': len(all_results), 'elapsed_seconds': round(time.monotonic()-started, 1)})
            centers, history = fit_centers(x, weights, k, seed, cfg['cluster_max_iterations'],
                                           cfg['cluster_convergence_fraction'])
            similarity = features @ centers.T
            top, top_idx = torch.topk(similarity, k=2, dim=1)
            assignment = top_idx[:, 0].cpu().numpy().astype(np.int16)
            own = top[:, 0].cpu().numpy().astype(np.float32)
            margin = (top[:, 0]-top[:, 1]).cpu().numpy().astype(np.float32)
            assignment[~valid_np] = -1
            own[~valid_np] = 0
            margin[~valid_np] = 0
            stem = f'k{k:02d}_seed{seed}'
            np.save(out/(stem+'_centers.npy'), centers.cpu().numpy())
            np.savez_compressed(out/(stem+'_assignments.npz'), cluster=assignment, core_cosine=own, margin=margin)
            summary = {'k': k, 'seed': seed, 'primary': bool(setting['primary']), 'history': history,
                       'clusters': cluster_report(assignment, own, bag_index, bags, k),
                       'mean_cosine_by_partition': {split: float(np.mean(own[(splits==split) & valid_np]))
                           for split in ['discovery','development','holdout']}}
            atomic(out/(stem+'_summary.json'), summary)
            all_results.append(summary)
            print('UNLABELED_CLUSTER_SETTING_COMPLETE', k, seed, 'iterations', len(history),
                  'converged', history[-1]['fraction_changed_windows'] < cfg['cluster_convergence_fraction'], flush=True)
            if setting['primary']:
                if primary_centers is not None:
                    raise ValueError('multiple primary cluster settings')
                primary_centers = centers.detach().clone()
                primary_assignment = assignment.copy()
                reps = representatives(assignment, own, margin, bag_index, starts, ends, bags,
                                       cfg['representatives_per_cluster'])
                atomic(out/'anonymous_representatives.json', {'representatives': reps,
                       'rule': 'discovery answers only; closest core then margin; max one per answer per cluster; overlap <= 2',
                       'counts_by_cluster': dict(Counter(str(r['anonymous_cluster']) for r in reps))})
            elif k == 8 and second_centers is None:
                second_centers = centers.detach().clone()
        if primary_centers is None or second_centers is None:
            raise ValueError('missing primary or stability initialization')
        center_similarities = (primary_centers @ second_centers.T).cpu().numpy()
        ri, ci = linear_sum_assignment(-center_similarities)
        stability = {'primary_k8_second_initialization_center_cosines': [float(center_similarities[a,b]) for a,b in zip(ri,ci)],
                     'mean_matched_center_cosine': float(center_similarities[ri,ci].mean()),
                     'interpretation': 'matched centers only; not a causal or independent-sample estimate'}
        result = {'status': 'complete', 'label_free': True, 'inputs': ['blind_span_index', 'blind_bags', 'gradient_sketches'],
                  'valid_windows': int(valid_np.sum()), 'zero_sketch_windows': int((~valid_np).sum()),
                  'discovery_windows': int(fit_np.sum()), 'results': all_results, 'initialization_stability': stability,
                  'script_sha256': sha(Path(__file__)), 'config_sha256': sha(CONFIG),
                  'elapsed_seconds': round(time.monotonic()-started, 2),
                  'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'limitations': cfg['limitations'], 'finished_utc': datetime.now(timezone.utc).isoformat()}
        atomic(out/'summary.json', result)
        atomic(status, {'status': 'complete', 'elapsed_seconds': result['elapsed_seconds']})
        print('UNLABELED_CLUSTER_ALL_COMPLETE', json.dumps({'valid': int(valid_np.sum()),
              'discovery': int(fit_np.sum()), 'matched_center_cosine': stability['mean_matched_center_cosine']}), flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed_or_interrupted', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
