#!/usr/bin/env python3
"""Compare original-space random windows of matched length at one SFT state."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_analysis_v0_1.json'


def atomic(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    if json.loads((out / 'exact_summary.json').read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('original-space analysis is incomplete')
    status = out / 'random_control_status.json'
    if status.exists():
        raise FileExistsError('refusing to overwrite random control')
    atomic(status, {'status': 'running', 'phase': 'loading'})
    try:
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 15.5 * 1024**3:
            raise RuntimeError('CUDA unavailable or below agreed free memory')
        torch.cuda.set_per_process_memory_fraction(0.45)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        with gzip.open(out / 'span_index.jsonl.gz', 'rt', encoding='utf8') as f:
            rows = [json.loads(line) for line in f]
        norms = np.load(out / 'exact_span_norms.npy', allow_pickle=False)
        if len(rows) != len(norms):
            raise ValueError('window/norm count mismatch')
        grouped = defaultdict(list)
        for r in rows:
            grouped[r['sample_id']].append(r)
        samples = []
        for sid, spans in sorted(grouped.items()):
            meta = json.loads((ROOT / spans[0]['metadata_file']).read_text(encoding='utf8'))
            raw = np.load(ROOT / spans[0]['gradient_file'], mmap_mode='r', allow_pickle=False)
            n = meta['target_tokens'] - 1
            g = torch.from_numpy(np.array(raw[:n], dtype=np.float32, copy=True)).to('cuda')
            if not bool(torch.isfinite(g).all()):
                raise ValueError('invalid gradient')
            by_length = defaultdict(list)
            for r in spans:
                if norms[r['index']] > cfg['min_direction_norm']:
                    by_length[r['length']].append(r)
            samples.append({'sample_id': sid, 'operation': spans[0]['operation'], 'step': spans[0]['step'],
                            'g': g, 'by_length': dict(by_length)})
            print('RANDOM_CONTROL_LOADED', len(samples), '/', len(grouped), flush=True)
        rng = np.random.default_rng(20261120)
        draws = 256
        pair_rows = []
        error_checks = []
        for ai, a in enumerate(samples):
            for b in samples[ai + 1:]:
                if a['step'] != b['step']:
                    continue
                gram = (a['g'] @ b['g'].T).cpu().numpy().astype(np.float64)
                prefix = np.pad(np.cumsum(np.cumsum(gram, axis=0), axis=1), ((1, 0), (1, 0)))
                for variant in ['all_positions', 'exclude_first_10_tokens']:
                    cosines = []
                    for repeat in range(draws):
                        available = [length for length in range(5, 16)
                                     if any(r['start'] >= (10 if variant == 'exclude_first_10_tokens' else 0) for r in a['by_length'].get(length, []))
                                     and any(r['start'] >= (10 if variant == 'exclude_first_10_tokens' else 0) for r in b['by_length'].get(length, []))]
                        if not available:
                            raise ValueError('no matched length windows')
                        length = int(rng.choice(available))
                        aa = [r for r in a['by_length'][length] if r['start'] >= (10 if variant == 'exclude_first_10_tokens' else 0)]
                        bb = [r for r in b['by_length'][length] if r['start'] >= (10 if variant == 'exclude_first_10_tokens' else 0)]
                        x, y = aa[int(rng.integers(len(aa)))], bb[int(rng.integers(len(bb)))]
                        s1, e1, s2, e2 = x['start'], x['end'], y['start'], y['end']
                        dot = prefix[e1, e2] - prefix[s1, e2] - prefix[e1, s2] + prefix[s1, s2]
                        cosine = dot / (norms[x['index']] * norms[y['index']])
                        cosines.append(float(cosine))
                        if len(error_checks) < 8 and repeat == 0 and variant == 'all_positions':
                            gx = a['g'][s1:e1].sum(dim=0)
                            gy = b['g'][s2:e2].sum(dim=0)
                            direct = float(torch.dot(gx, gy) / (torch.linalg.vector_norm(gx) * torch.linalg.vector_norm(gy)))
                            error_checks.append(abs(direct - cosine))
                            if error_checks[-1] > 1e-4:
                                raise RuntimeError('cross-sample Gram cosine disagrees with direct sum')
                    pair_rows.append({'sample_a': a['sample_id'], 'sample_b': b['sample_id'], 'step': a['step'],
                                      'operation_a': a['operation'], 'operation_b': b['operation'],
                                      'same_function': a['operation'] == b['operation'], 'variant': variant,
                                      'draws': draws, 'mean_cosine': float(np.mean(cosines)), 'median_cosine': float(np.median(cosines))})
                print('RANDOM_CONTROL_PAIR', len(pair_rows) // 2, flush=True)
        with (out / 'random_length_matched_pairs.jsonl').open('x', encoding='utf8', newline='\n') as f:
            for row in pair_rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        aggregate = {}
        for variant in ['all_positions', 'exclude_first_10_tokens']:
            aggregate[variant] = {}
            for same in [True, False]:
                subset = [r['mean_cosine'] for r in pair_rows if r['variant'] == variant and r['same_function'] == same]
                aggregate[variant]['same_function' if same else 'different_function'] = {
                    'distinct_sample_pairs': len(subset), 'mean_pair_average': float(np.mean(subset)) if subset else None,
                    'median_pair_average': float(np.median(subset)) if subset else None}
        report = {'status': 'complete', 'seed': 20261120, 'draws_per_sample_pair_per_variant': draws,
                  'length_sampling': 'uniform among available lengths 5..15; two windows sampled independently with same length',
                  'pairing': 'different samples at the same SFT optimizer step only', 'aggregates': aggregate,
                  'direct_gram_cosine_abs_error_max': max(error_checks),
                  'limits': ['Random windows are not selected by function labels or learned centers; the task labels still group sample pairs.',
                             'Sample pairs and their 256 window draws are dependent and do not provide 256 independent examples.',
                             'Excluding first 10 token positions does not erase preceding template context.',
                             'Tasks, languages, sources and formats remain confounded; results are exploratory.'],
                  'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'finished_utc': datetime.now(timezone.utc).isoformat()}
        atomic(out / 'random_length_matched_summary.json', report)
        atomic(status, report)
        print('RANDOM_CONTROL_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed', 'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
