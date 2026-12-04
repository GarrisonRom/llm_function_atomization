#!/usr/bin/env python3
"""Inspect exact-anchor full-loss gradient energy across LoRA parameter blocks."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
DYNAMIC = BASE / 'dynamic_probes'
DEST = DYNAMIC / 'lora_block_gradient_audit_v1_1'
OPS = ('produce', 'judge', 'choose', 'change')
STAGES = (0, 313, 626)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    analysis_path = DYNAMIC / 'analysis_v1_1/summary.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    if analysis['status'] != 'complete_descriptive_not_causal':
        raise ValueError('dynamic analysis incomplete')
    partial = DEST.with_name(DEST.name + '.partial')
    if DEST.exists() or partial.exists():
        raise FileExistsError(DEST)
    rows, buckets = [], defaultdict(list)
    for op in OPS:
        result_path = DYNAMIC / op / 'result.json'
        result = json.loads(result_path.read_text(encoding='utf8'))
        if (result['status'] != 'complete_unreviewed_dynamic_probes'
                or analysis['source_results_sha256'][op] != sha(result_path)):
            raise ValueError('source result mismatch: ' + op)
        coordinates_path = BASE / 'ordinary' / op / 'parameter_coordinates.json'
        coordinates = json.loads(coordinates_path.read_text(encoding='utf8'))
        slices, offset = [], 0
        for item in coordinates:
            name, size = item['name'], item['elements']
            a_or_b = 'A' if '.lora_A.' in name else 'B' if '.lora_B.' in name else None
            q_or_v = 'q' if '.q_proj.' in name else 'v' if '.v_proj.' in name else None
            if a_or_b is None or q_or_v is None or int(np.prod(item['shape'])) != size:
                raise ValueError('unexpected adapter coordinate: ' + name)
            slices.append((offset, offset + size, a_or_b, q_or_v))
            offset += size
        for stage in STAGES:
            anchors = 0
            for path in sorted((DYNAMIC / op / 'shards').glob(f'{stage:04d}_*.npz')):
                with np.load(path, allow_pickle=False) as archive:
                    exact = archive['exact_full']
                    if not exact.size:
                        continue
                    meta = json.loads(archive['metadata'].tobytes())
                    if exact.shape != (offset,) or not np.isfinite(exact).all() or meta['operation'] != op:
                        raise ValueError('invalid exact anchor: ' + str(path))
                    squares = defaultdict(float)
                    for start, end, ab, qv in slices:
                        block = exact[start:end].astype(np.float64)
                        val = float(np.dot(block, block))
                        squares[ab] += val
                        squares[qv] += val
                        squares[ab + '_' + qv] += val
                    total = squares['A'] + squares['B']
                    if total <= 0 or not np.isfinite(total) or not np.isclose(squares['q'] + squares['v'], total):
                        raise ValueError('invalid anchor norm')
                    shares = {key: squares[key] / total for key in ('A', 'B', 'q', 'v', 'A_q', 'A_v', 'B_q', 'B_v')}
                    record = {'operation': op, 'stage': stage, 'split': meta['split'],
                              'task_family': meta['task_family'], 'pair_id': meta['pair_id'],
                              'sample_id': meta['sample_id'], 'gradient_l2': total**.5,
                              'squared_gradient_fraction': shares, 'exact_a_l2': squares['A']**.5,
                              'exact_b_l2': squares['B']**.5, 'source_shard_sha256': sha(path)}
                    rows.append(record)
                    for name, value in shares.items():
                        buckets[(op, stage, name)].append(value)
                    anchors += 1
            if anchors != 10:
                raise ValueError(f'unexpected exact anchor count: {op}/{stage}/{anchors}')
    partial.mkdir(parents=True)
    raw_path = partial / 'anchors.jsonl'
    with raw_path.open('x', encoding='utf8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    groups = []
    for key, values in sorted(buckets.items()):
        array = np.asarray(values)
        groups.append({'operation': key[0], 'stage': key[1], 'block': key[2], 'n': len(values),
                       'median': float(np.median(array)), 'min': float(array.min()), 'max': float(array.max())})
    report = {'status': 'complete_descriptive_not_causal', 'anchors': len(rows),
              'definition': 'squared L2 norm of loss gradient in block divided by squared L2 norm in all trainable Q+V LoRA parameters',
              'source_analysis_sha256': sha(analysis_path), 'raw_sha256': sha(raw_path),
              'script_sha256': sha(Path(__file__)), 'groups': groups,
              'limitations': ['10 exact full-gradient anchors per operation and checkpoint, selected by family and split.',
                  'The anchors are reused across checkpoints and are not independent replicates.',
                  'A/B and Q/V parameter blocks differ in size and parameterization.',
                  'Squared-gradient fractions do not establish causal contribution, learned ability or actual AdamW update fractions.',
                  'Weight decay can change a parameter even when its loss gradient is zero.',
                  'Loss gradients are teacher-forced eval-mode recomputations, not stochastic training batches.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, DEST)
    print('LORA_BLOCK_AUDIT_COMPLETE', json.dumps({'anchors': len(rows),
          'A_shares': [x for x in groups if x['block'] == 'A']}), flush=True)


if __name__ == '__main__':
    main()
