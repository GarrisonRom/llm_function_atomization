#!/usr/bin/env python3
"""Index every overlapping 5..15 token span from actual online SFT gradients.

The exact uncompressed span sum is recoverable from the immutable token-gradient
arrays. CountSketch is a linear approximation used only as an analysis index.
"""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_analysis_scaled_v0_2.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def span_count(n, lower, upper):
    return sum(max(0, n - width + 1) for width in range(lower, upper + 1))


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    capture = ROOT / cfg['capture_directory']
    output = ROOT / cfg['output_directory']
    if output.exists():
        raise FileExistsError('refusing to overwrite: ' + str(output))
    lower, upper = cfg['min_span_tokens'], cfg['max_span_tokens']
    if (lower, upper, cfg['max_selected_overlap']) != (5, 15, 2):
        raise ValueError('unexpected user-approved window contract')
    summary = json.loads((capture / 'summary.json').read_text(encoding='utf8'))
    if summary.get('status') != 'complete':
        raise ValueError('capture is not complete')
    coordinate_path = capture / 'parameter_coordinates.json'
    coords = json.loads(coordinate_path.read_text(encoding='utf8'))
    size = coords['selected_count']
    if size != coords['total_trainable_count']:
        raise ValueError('capture does not contain all trainable adapter parameters')
    cursor = 0
    for coordinate in coords['coordinates']:
        if coordinate['start'] != cursor or coordinate['end'] <= cursor or np.prod(coordinate['shape']) != coordinate['end'] - cursor:
            raise ValueError('parameter coordinate layout invalid')
        cursor = coordinate['end']
    if cursor != size:
        raise ValueError('incomplete parameter coordinates')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_directory'], local_files_only=True)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError('unknown EOS token id')

    sequences = []
    total_spans = 0
    seen = set()
    for meta_path in sorted((capture / 'sequences').glob('*/metadata.json')):
        meta = json.loads(meta_path.read_text(encoding='utf8'))
        if meta.get('status') != 'complete_sequence' or meta['operation'] not in cfg['operations']:
            raise ValueError('incomplete or unknown sequence: ' + str(meta_path))
        if meta['sample_id'] in seen:
            raise ValueError('sample repeated: ' + meta['sample_id'])
        seen.add(meta['sample_id'])
        ids = meta['target_token_ids']
        if len(ids) != meta['target_tokens'] or ids[-1] != eos_id:
            raise ValueError('target length or terminal EOS mismatch: ' + str(meta_path))
        grad_path = meta_path.parent / 'token_gradients.npy'
        arr = np.load(grad_path, mmap_mode='r', allow_pickle=False)
        if arr.shape != (len(ids), size) or arr.dtype != np.float32:
            raise ValueError('gradient shape or dtype mismatch: ' + str(grad_path))
        n = len(ids) - 1
        count = span_count(n, lower, upper)
        total_spans += count
        sequences.append({'meta_path': meta_path, 'meta': meta, 'gradient': grad_path, 'n': n, 'count': count})
    if len(sequences) != summary['completed_sequences'] or len(sequences) != summary['counts']['produce'] * len(cfg['operations']):
        raise ValueError('sequence count disagrees with completed capture')
    if total_spans == 0:
        raise ValueError('no legal spans in capture')
    output.mkdir(parents=True)
    try:
        dim = cfg['sketch_dimensions']
        rng = np.random.default_rng(cfg['sketch_seed'])
        bucket = rng.integers(0, dim, size=size, dtype=np.int32)
        sign = rng.integers(0, 2, size=size, dtype=np.int8) * 2 - 1
        map_hash = hashlib.sha256(bucket.tobytes() + sign.tobytes()).hexdigest()
        features = np.lib.format.open_memmap(output / 'span_sketches.npy.partial', mode='w+', dtype=np.float32, shape=(total_spans, dim))
        write_json(output / 'status.json', {'status': 'running', 'completed_sequences': 0, 'total_sequences': len(sequences), 'total_spans': total_spans})
        row_index = 0
        counts = Counter()
        with gzip.open(output / 'span_index.jsonl.gz.partial', 'wt', encoding='utf8', newline='\n') as out:
            for seq_no, entry in enumerate(sequences):
                meta, n = entry['meta'], entry['n']
                g = np.load(entry['gradient'], mmap_mode='r', allow_pickle=False)
                token_sketch = np.empty((n, dim), dtype=np.float64)
                for t in range(n):
                    token = np.asarray(g[t])
                    if not np.isfinite(token).all():
                        raise ValueError('non-finite token gradient at ' + str(entry['gradient']))
                    token_sketch[t] = np.bincount(bucket, weights=token * sign, minlength=dim)
                prefix = np.vstack([np.zeros((1, dim), dtype=np.float64), np.cumsum(token_sketch, axis=0)])
                first = row_index
                for width in range(lower, min(upper, n) + 1):
                    for start in range(0, n - width + 1):
                        end = start + width
                        features[row_index] = prefix[end] - prefix[start]
                        record = {'index': row_index, 'sample_id': meta['sample_id'], 'group': meta['pair_id'],
                                  'operation': meta['operation'], 'step': meta['step'], 'task_family': meta['task_family'],
                                  'language': meta['language'], 'source_domain': meta['source_domain'],
                                  'analysis_partition': meta['analysis_partition'],
                                  'start': start, 'end': end, 'length': width,
                                  'gradient_file': str(entry['gradient'].relative_to(ROOT)),
                                  'metadata_file': str(entry['meta_path'].relative_to(ROOT))}
                        out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                        row_index += 1
                if row_index - first != entry['count']:
                    raise RuntimeError('enumerated span count mismatch')
                counts[meta['operation']] += entry['count']
                features.flush()
                write_json(output / 'status.json', {'status': 'running', 'completed_sequences': seq_no + 1,
                           'total_sequences': len(sequences), 'completed_spans': row_index, 'total_spans': total_spans})
                print('SPAN_INDEX_PROGRESS', seq_no + 1, '/', len(sequences), 'spans', row_index, '/', total_spans, flush=True)
        if row_index != total_spans:
            raise RuntimeError('total span count mismatch')
        features.flush()
        del features
        os.replace(output / 'span_sketches.npy.partial', output / 'span_sketches.npy')
        os.replace(output / 'span_index.jsonl.gz.partial', output / 'span_index.jsonl.gz')
        report = {'status': 'indexed', 'sequences': len(sequences), 'span_count': total_spans,
                  'span_count_by_operation': dict(counts), 'sketch_dimensions': dim, 'sketch_seed': cfg['sketch_seed'],
                  'sketch_map_sha256': map_hash, 'coordinates_sha256': sha(coordinate_path),
                  'capture_summary_sha256': sha(capture / 'summary.json'), 'config_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)), 'eos_id_excluded_from_windows': eos_id,
                  'window_coordinates': 'zero-based [start,end) relative to the target, terminal EOS excluded',
                  'gradient_definition': 'sum of the recorded per-token SFT loss gradients at identical parameter coordinates',
                  'sketch_definition': 'fixed signed CountSketch of the unnormalized span gradient sum',
                  'no_physical_span_copies': True, 'finished_utc': datetime.now(timezone.utc).isoformat()}
        write_json(output / 'index_summary.json', report)
        write_json(output / 'status.json', report)
        print('SPAN_INDEX_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        report = {'status': 'failed', 'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        write_json(output / 'status.json', report)
        raise


if __name__ == '__main__':
    main()
