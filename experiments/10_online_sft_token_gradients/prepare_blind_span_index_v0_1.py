#!/usr/bin/env python3
"""Create label-free span metadata and a fixed material-group split.

The input index contains labels, but only index, anonymous identities, span
bounds and checkpoint number are exported. The cluster program must consume
only this artifact plus the numerical gradient sketches.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/unlabeled_span_mil_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest(*args):
    return hashlib.sha256('|'.join(map(str, args)).encode('utf8')).hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name+'.partial.'+str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    analysis = ROOT/cfg['analysis_directory']
    output = ROOT/cfg['output_directory']
    if output.exists():
        raise FileExistsError('refusing to overwrite '+str(output))
    if shutil.disk_usage(output.parent).free < cfg['disk_min_remaining_gib']*1024**3:
        raise RuntimeError('disk reserve unavailable')
    if (cfg['minimum_span_tokens'], cfg['maximum_span_tokens']) != (5, 15):
        raise ValueError('span contract must be 5..15')
    percentages = cfg['split_percentages']
    if set(percentages) != {'discovery', 'development', 'holdout'} or sum(percentages.values()) != 100:
        raise ValueError('invalid blind split percentages')
    summary = json.loads((analysis/'index_summary.json').read_text(encoding='utf8'))
    if summary['status'] != 'indexed' or summary['span_count'] != cfg['expected_spans']:
        raise ValueError('source span index is incomplete')
    sketches_path = analysis/'span_sketches.npy'
    sketches = np.load(sketches_path, mmap_mode='r', allow_pickle=False)
    if sketches.shape != (cfg['expected_spans'], cfg['sketch_dimensions']) or sketches.dtype != np.float32:
        raise ValueError('source sketch shape/dtype mismatch')
    del sketches
    output.mkdir(parents=True)
    status = output/'status.json'
    atomic(status, {'status': 'preparing_blind_index'})
    try:
        bag_index = np.empty(cfg['expected_spans'], dtype=np.int32)
        starts = np.empty(cfg['expected_spans'], dtype=np.int32)
        ends = np.empty(cfg['expected_spans'], dtype=np.int32)
        bag_lookup = {}
        bags = []
        group_splits = {}
        rows = 0
        source = analysis/'span_index.jsonl.gz'
        with gzip.open(source, 'rt', encoding='utf8') as stream:
            for line in stream:
                item = json.loads(line)
                if rows >= cfg['expected_spans'] or item['index'] != rows:
                    raise ValueError('span rows are not in index order')
                start, end = int(item['start']), int(item['end'])
                if start < 0 or end-start != item['length'] or not 5 <= end-start <= 15:
                    raise ValueError('invalid candidate span bounds')
                sample_hash = digest('answer', item['sample_id'])
                group_hash = digest('material_group', item['group'])
                if sample_hash not in bag_lookup:
                    meta_path = (ROOT/item['metadata_file']).resolve()
                    capture_sequences = (ROOT/cfg['capture_directory']/'sequences').resolve()
                    if not meta_path.is_relative_to(capture_sequences):
                        raise ValueError('capture metadata escapes expected directory')
                    meta = json.loads(meta_path.read_text(encoding='utf8'))
                    if (meta['status'] != 'complete_sequence' or meta['sample_id'] != item['sample_id'] or
                            meta['target_tokens'] != len(meta['target_token_ids'])):
                        raise ValueError('capture metadata does not match indexed answer')
                    split_value = int(digest('split', cfg['split_seed'], item['group'])[:16], 16) % 100
                    split = ('discovery' if split_value < percentages['discovery'] else
                             'development' if split_value < percentages['discovery']+percentages['development'] else 'holdout')
                    if group_hash in group_splits and group_splits[group_hash] != split:
                        raise ValueError('same group assigned to different partitions')
                    group_splits[group_hash] = split
                    bag_lookup[sample_hash] = len(bags)
                    bags.append({'bag_id': len(bags), 'answer_hash': sample_hash, 'group_hash': group_hash,
                                 'split': split, 'step': int(item['step']), 'span_count': 0,
                                 'target_tokens_excluding_eos': int(meta['target_tokens'])-1})
                bid = bag_lookup[sample_hash]
                bag = bags[bid]
                if bag['group_hash'] != group_hash or bag['step'] != int(item['step']):
                    raise ValueError('one answer has inconsistent group or step')
                bag['span_count'] += 1
                bag_index[rows], starts[rows], ends[rows] = bid, start, end
                rows += 1
        if rows != cfg['expected_spans'] or len(bags) != cfg['expected_answers']:
            raise ValueError('span or answer count differs from capture')
        for bag in bags:
            indices = np.flatnonzero(bag_index == bag['bag_id'])
            if len(indices) != bag['span_count'] or not len(indices):
                raise ValueError('bag span count differs')
            length = int(ends[indices].max())
            if length != bag['target_tokens_excluding_eos']:
                raise ValueError('indexed windows do not reach the captured answer boundary')
            for width in range(5, 16):
                observed = np.sort(starts[indices[(ends[indices]-starts[indices]) == width]])
                expected = np.arange(max(length-width+1, 0), dtype=np.int32)
                if not np.array_equal(observed, expected):
                    raise ValueError('missing, duplicated, or invalid contiguous candidate window')
        split_counts = Counter(b['split'] for b in bags)
        if any(split_counts[s] < 8 for s in percentages):
            raise ValueError('a blind partition has too few answers')
        np.savez(output/'blind_span_index.npz', bag_index=bag_index, start=starts, end=ends)
        bag_file = output/'blind_bags.json'
        atomic(bag_file, {'bags': bags, 'split_counts': dict(split_counts),
                          'group_count': len(group_splits),
                          'split_method': 'sha256 of seed and material-group identifier; no functionality labels',
                          'excluded_fields': ['operation', 'source', 'task', 'language', 'text']})
        report = {'status': 'blind_index_complete', 'span_count': rows, 'answers': len(bags),
                  'split_counts': dict(split_counts), 'index_sha256': sha(source),
                  'sketch_sha256': sha(sketches_path), 'configuration_sha256': sha(CONFIG),
                  'script_sha256': sha(Path(__file__)), 'blind_index_sha256': sha(output/'blind_span_index.npz'),
                  'blind_bags_sha256': sha(bag_file), 'finished_utc': datetime.now(timezone.utc).isoformat(),
                  'limitations': cfg['limitations']}
        atomic(output/'blind_index_provenance.json', report)
        atomic(status, report)
        print('BLIND_INDEX_COMPLETE', json.dumps({'spans': rows, 'answers': len(bags),
              'splits': dict(split_counts)}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
