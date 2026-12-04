#!/usr/bin/env python3
"""Re-fit and select span-gradient directions in the original LoRA space.

All span vectors are sums of recorded per-token SFT gradients. Norms are
computed from token Gram matrices; center sums use range-add token weights, so
every candidate participates without materializing 15k high-dimensional copies.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import json
import os
from pathlib import Path
import re
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_analysis_v0_1.json'


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def overlap(a, b):
    return max(0, min(a['end'], b['end']) - max(a['start'], b['start']))


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    capture = ROOT / cfg['capture_directory']
    prior = json.loads((out / 'analysis_summary.json').read_text(encoding='utf8'))
    if prior.get('status') != 'complete':
        raise ValueError('initial analysis is not complete')
    status = out / 'exact_status.json'
    if status.exists():
        raise FileExistsError('refusing to overwrite original-space analysis')
    write_json(status, {'status': 'running', 'phase': 'loading'})
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        free, total = torch.cuda.mem_get_info()
        if free < 15.5 * 1024**3:
            raise RuntimeError('GPU does not have the agreed free memory')
        torch.cuda.set_per_process_memory_fraction(0.45)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        with gzip.open(out / 'span_index.jsonl.gz', 'rt', encoding='utf8') as f:
            records = [json.loads(line) for line in f]
        with gzip.open(out / 'span_scores.jsonl.gz', 'rt', encoding='utf8') as f:
            approximate = [json.loads(line) for line in f]
        if len(records) != len(approximate) or any(a['index'] != i or r['index'] != i for i, (r, a) in enumerate(zip(records, approximate))):
            raise ValueError('candidate/score indices differ')
        n_candidates = len(records)
        centers_meta = prior['centers']
        operations = cfg['operations']
        center_ops = [c['operation'] for c in centers_meta]
        center_ids_by_op = {op: [j for j, x in enumerate(center_ops) if x == op] for op in operations}
        if any(not values for values in center_ids_by_op.values()):
            raise ValueError('missing function center')
        seqs = defaultdict(list)
        for i, rec in enumerate(records):
            seqs[rec['sample_id']].append(i)
        seqs = dict(sorted(seqs.items()))
        coords = json.loads((capture / 'parameter_coordinates.json').read_text(encoding='utf8'))
        size = coords['selected_count']
        discovery = np.asarray([r['partition'] == 'discovery' for r in approximate])
        assignment = np.asarray([r['own_center'] for r in approximate], dtype=np.int32)
        norms = np.zeros(n_candidates, dtype=np.float64)
        comparisons = []

        def load_sequence(indices):
            rec = records[indices[0]]
            meta = json.loads((ROOT / rec['metadata_file']).read_text(encoding='utf8'))
            n = meta['target_tokens'] - 1
            raw = np.load(ROOT / rec['gradient_file'], mmap_mode='r', allow_pickle=False)
            if raw.shape != (meta['target_tokens'], size):
                raise ValueError('unexpected gradient shape')
            g = torch.from_numpy(np.array(raw[:n], dtype=np.float32, copy=True)).to('cuda')
            if not bool(torch.isfinite(g).all()):
                raise ValueError('non-finite source gradient')
            return g

        print('EXACT_NORM_START', len(seqs), 'samples', n_candidates, 'spans', flush=True)
        for pos, (sid, indices) in enumerate(seqs.items()):
            g = load_sequence(indices)
            gram = (g @ g.T).cpu().numpy().astype(np.float64)
            gram = (gram + gram.T) * 0.5
            p = np.pad(np.cumsum(np.cumsum(gram, axis=0), axis=1), ((1, 0), (1, 0)))
            starts = np.asarray([records[i]['start'] for i in indices])
            ends = np.asarray([records[i]['end'] for i in indices])
            squared = p[ends, ends] - p[starts, ends] - p[ends, starts] + p[starts, starts]
            tolerance = max(float(np.max(np.abs(squared))) * 1e-7, 1e-28)
            if np.any(squared < -tolerance):
                raise RuntimeError('negative original-space squared span norm')
            norms[indices] = np.sqrt(np.maximum(squared, 0))
            for i in [indices[0], indices[len(indices) // 2], indices[-1]]:
                rec = records[i]
                direct = float(torch.linalg.vector_norm(g[rec['start']:rec['end']].sum(dim=0)).item())
                error = abs(direct - norms[i]) / max(direct, 1e-30)
                comparisons.append(error)
                if error > 0.001:
                    raise RuntimeError('Gram norm and direct span-sum norm disagree: ' + str(error))
            del g
            write_json(status, {'status': 'running', 'phase': 'original_norms', 'completed_sequences': pos + 1, 'total_sequences': len(seqs)})
            print('EXACT_NORM_PROGRESS', pos + 1, '/', len(seqs), flush=True)
        usable = norms > cfg['min_direction_norm']
        labels = np.asarray([r['operation'] for r in records])
        groups = np.asarray([r['group'] for r in records])
        if not usable.all():
            print('ZERO_NORM_SPANS', int((~usable).sum()), flush=True)
        np.save(out / 'exact_span_norms.npy', norms)

        def compute_centers(assign):
            centers = torch.zeros((len(centers_meta), size), dtype=torch.float32, device='cuda')
            supports = [set() for _ in centers_meta]
            for sid, indices in seqs.items():
                if not discovery[indices[0]]:
                    continue
                valid = [i for i in indices if usable[i]]
                if not valid:
                    continue
                g = load_sequence(indices)
                n = g.shape[0]
                for c in center_ids_by_op[records[indices[0]]['operation']]:
                    ix = np.asarray([i for i in valid if assign[i] == c], dtype=np.int64)
                    if len(ix) == 0:
                        continue
                    supports[c].add(records[ix[0]]['group'])
                    starts = np.asarray([records[i]['start'] for i in ix])
                    ends = np.asarray([records[i]['end'] for i in ix])
                    difference = np.zeros(n + 1, dtype=np.float64)
                    weights = 1.0 / (len(valid) * norms[ix])
                    np.add.at(difference, starts, weights)
                    np.add.at(difference, ends, -weights)
                    coefficients = torch.as_tensor(np.cumsum(difference[:-1]), dtype=torch.float32, device='cuda')
                    centers[c].add_(g.T @ coefficients)
                del g
            for c, support in enumerate(supports):
                if len(support) < cfg['minimum_distinct_samples_per_core']:
                    raise RuntimeError('original-space cluster lacks independent samples: ' + str(c))
            sizes = torch.linalg.vector_norm(centers, dim=1)
            if bool((sizes <= cfg['min_direction_norm']).any()):
                raise RuntimeError('degenerate original-space center')
            return centers / sizes[:, None], supports

        def score_centers(centers):
            score = np.full((n_candidates, len(centers_meta)), np.nan, dtype=np.float32)
            for sid, indices in seqs.items():
                g = load_sequence(indices)
                dot = (g @ centers.T).cpu().numpy().astype(np.float64)
                prefix = np.vstack([np.zeros((1, len(centers_meta))), np.cumsum(dot, axis=0)])
                starts = np.asarray([records[i]['start'] for i in indices])
                ends = np.asarray([records[i]['end'] for i in indices])
                valid = usable[indices]
                values = np.zeros((len(indices), len(centers_meta)), dtype=np.float64)
                values[valid] = (prefix[ends[valid]] - prefix[starts[valid]]) / norms[np.asarray(indices)[valid], None]
                score[indices] = values
                del g
            return score

        for iteration in range(5):
            write_json(status, {'status': 'running', 'phase': 'centers', 'iteration': iteration + 1})
            centers, supports = compute_centers(assignment)
            cosine = score_centers(centers)
            updated = assignment.copy()
            for op, ids in center_ids_by_op.items():
                ix = np.flatnonzero((labels == op) & discovery & usable)
                updated[ix] = np.asarray(ids)[np.argmax(cosine[np.ix_(ix, ids)], axis=1)]
            changed = int(np.sum(updated[discovery & usable] != assignment[discovery & usable]))
            print('EXACT_CLUSTER_ITERATION', iteration + 1, 'changed', changed, flush=True)
            if changed == 0:
                break
            assignment = updated
        else:
            raise RuntimeError('original-space clustering did not converge within 5 iterations')
        np.save(out / 'exact_centers.npy', centers.cpu().numpy())
        class_scores = np.column_stack([np.max(cosine[:, center_ids_by_op[op]], axis=1) for op in operations])
        op_id = np.asarray([operations.index(op) for op in labels])
        own = class_scores[np.arange(n_candidates), op_id]
        rivals = class_scores.copy()
        rivals[np.arange(n_candidates), op_id] = -np.inf
        other = np.max(rivals, axis=1)
        margin = own - other
        predicted = np.argmax(class_scores, axis=1)
        chosen = np.zeros(n_candidates, dtype=bool)
        for sid, indices in seqs.items():
            ranked = sorted((i for i in indices if usable[i] and margin[i] > 0), key=lambda i: (-float(margin[i]), -float(own[i]), i))
            selected = []
            for i in ranked:
                if all(overlap(records[i], records[j]) <= cfg['max_selected_overlap'] for j in selected):
                    chosen[i] = True
                    selected.append(i)
            if any(overlap(records[i], records[j]) > cfg['max_selected_overlap'] for p, i in enumerate(selected) for j in selected[p + 1:]):
                raise RuntimeError('invalid overlap')
        with gzip.open(out / 'exact_scores.jsonl.gz.partial', 'wt', encoding='utf8', newline='\n') as dest:
            for i, rec in enumerate(records):
                ids = center_ids_by_op[rec['operation']]
                center = ids[int(np.argmax(cosine[i, ids]))]
                obj = {'index': i, 'partition': approximate[i]['partition'], 'usable': bool(usable[i]),
                       'original_norm': float(norms[i]), 'own_center': center,
                       'own_cosine': float(own[i]) if usable[i] else None,
                       'closest_other_cosine': float(other[i]) if usable[i] else None,
                       'margin': float(margin[i]) if usable[i] else None,
                       'nearest_function': operations[int(predicted[i])] if usable[i] else None, 'selected': bool(chosen[i])}
                dest.write(json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n')
        os.replace(out / 'exact_scores.jsonl.gz.partial', out / 'exact_scores.jsonl.gz')
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_directory'], local_files_only=True)
        reps, raw_vectors = [], []
        for sid, indices in seqs.items():
            eligible = [i for i in indices if chosen[i]]
            if not eligible:
                continue
            i = max(eligible, key=lambda j: (float(margin[j]), -j))
            rec = records[i]
            gradient = np.load(ROOT / rec['gradient_file'], mmap_mode='r', allow_pickle=False)
            vec = np.sum(gradient[rec['start']:rec['end']], axis=0, dtype=np.float64)
            vnorm = float(np.linalg.norm(vec))
            raw_vectors.append((vec / vnorm).astype(np.float32))
            meta = json.loads((ROOT / rec['metadata_file']).read_text(encoding='utf8'))
            reps.append({'index': i, 'sample_id': sid, 'operation': rec['operation'], 'step': rec['step'],
                         'partition': approximate[i]['partition'], 'start': rec['start'], 'end': rec['end'],
                         'length': rec['length'], 'original_margin': float(margin[i]), 'original_norm': vnorm,
                         'text': tokenizer.decode(meta['target_token_ids'][rec['start']:rec['end']], skip_special_tokens=False)})
        raw_vectors = np.asarray(raw_vectors, dtype=np.float32)
        write_json(out / 'exact_representatives.json', {'items': reps, 'description': 'highest positive original-space margin among selected spans per sample'})
        pairwise = defaultdict(list)
        for i, a in enumerate(reps):
            for j in range(i + 1, len(reps)):
                b = reps[j]
                key = ('same_step_' if a['step'] == b['step'] else 'different_step_') + ('same_function' if a['operation'] == b['operation'] else 'different_function')
                pairwise[key].append(float(raw_vectors[i] @ raw_vectors[j]))
        pair_summary = {k: {'pairs': len(v), 'mean': float(np.mean(v)), 'median': float(np.median(v))} for k, v in pairwise.items()}
        grouped = defaultdict(list)
        for i, rep in enumerate(reps):
            grouped[(rep['operation'], rep['step'])].append(i)
        layers = defaultdict(list)
        for item in coords['coordinates']:
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', item['name'])
            if not match:
                raise ValueError('invalid parameter name')
            layers[int(match.group(1))].append(item)
        with (out / 'exact_layer_statistics.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['operation', 'step', 'layer', 'samples', 'mean_fraction_of_squared_norm', 'same_layer_cosine', 'valid_pairs'])
            writer.writeheader()
            for (op, step), ix in sorted(grouped.items()):
                for layer, blocks in sorted(layers.items()):
                    mat = np.concatenate([raw_vectors[ix, b['start']:b['end']] for b in blocks], axis=1)
                    mag = np.linalg.norm(mat, axis=1)
                    ps = [float(mat[a] @ mat[b] / (mag[a] * mag[b])) for a in range(len(ix)) for b in range(a + 1, len(ix)) if mag[a] > 0 and mag[b] > 0]
                    writer.writerow({'operation': op, 'step': step, 'layer': layer, 'samples': len(ix),
                                     'mean_fraction_of_squared_norm': float(np.mean(mag ** 2)),
                                     'same_layer_cosine': float(np.mean(ps)) if ps else '', 'valid_pairs': len(ps)})
        with (out / 'exact_top_parameter_coordinates.jsonl').open('w', encoding='utf8', newline='\n') as f:
            for (op, step), ix in sorted(grouped.items()):
                if len(ix) < cfg['minimum_distinct_samples_per_core']:
                    continue
                mean = np.mean(raw_vectors[ix], axis=0)
                n_top = min(20, len(mean))
                top = np.argpartition(np.abs(mean), -n_top)[-n_top:]
                for pos in top[np.argsort(-np.abs(mean[top]))]:
                    block = next(b for b in coords['coordinates'] if b['start'] <= pos < b['end'])
                    position = [int(x) for x in np.unravel_index(int(pos - block['start']), block['shape'])]
                    vals = raw_vectors[ix, pos]
                    f.write(json.dumps({'operation': op, 'step': step, 'parameter_name': block['name'], 'position': position,
                        'mean_signed_normalized_gradient': float(mean[pos]), 'sample_count': len(ix),
                        'same_sign_fraction': float(np.mean(np.sign(vals) == np.sign(mean[pos])))}, ensure_ascii=False) + '\n')
        partition_stats = {}
        for label, mask in [('discovery', discovery), ('holdout', ~discovery)]:
            partition_stats[label] = {}
            for op in operations:
                valid = mask & usable & (labels == op)
                partition_stats[label][op] = {'candidates': int(valid.sum()), 'selected': int((valid & chosen).sum()),
                    'positive_margin_fraction': float((margin[valid] > 0).mean()) if valid.any() else None,
                    'sample_count': len(set(np.asarray([r['sample_id'] for r in records])[valid]))}
        approximate_selected = {i for i, a in enumerate(approximate) if a['selected']}
        exact_selected = set(np.flatnonzero(chosen).tolist())
        sketch_margin_error = [abs(float(margin[i]) - a['margin']) for i, a in enumerate(approximate) if usable[i] and a['margin'] is not None]
        report = {'status': 'complete', 'samples': len(seqs), 'all_candidates': n_candidates, 'usable_candidates': int(usable.sum()),
            'selected': int(chosen.sum()), 'core_count_by_function': {k: len(v) for k, v in center_ids_by_op.items()},
            'core_distinct_sample_support': [len(x) for x in supports], 'partition_statistics': partition_stats,
            'gram_vs_direct_span_sum_relative_error': {'count': len(comparisons), 'median': float(np.median(comparisons)), 'max': float(max(comparisons))},
            'approximate_vs_original_margin_absolute_error': {'median': float(np.median(sketch_margin_error)), 'p90': float(np.quantile(sketch_margin_error, .9))},
            'approximate_selection_count': len(approximate_selected), 'both_selections': len(approximate_selected & exact_selected),
            'selection_jaccard': len(approximate_selected & exact_selected) / len(approximate_selected | exact_selected) if approximate_selected | exact_selected else None,
            'original_representative_pair_cosines': pair_summary, 'representative_samples': len(reps),
            'training': 'label-guided class-specific spherical centers; equal total weight per discovery sample',
            'selection': 'positive own-versus-nearest-other original-space cosine margin; greedily limit overlap to 2 tokens',
            'limitations': ['Only 16 weakly screened samples and 2 SFT steps; discovery and holdout groups contain only 3 and 1 samples per function.',
                            'Same-step comparisons have two examples per function, and selected pairs are not independent.',
                            'Functional labels apply to whole answers, not necessarily individual spans.',
                            'Model state, task family, source, language and format can explain apparent differences.',
                            'These are Q/V LoRA coordinates, not direct base-model neuron identities.',
                            'No downstream parameter intervention has established a benefit.'],
            'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
            'finished_utc': datetime.now(timezone.utc).isoformat()}
        write_json(out / 'exact_summary.json', report)
        write_json(status, report)
        print('ORIGINAL_SPACE_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write_json(status, {'status': 'failed', 'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
