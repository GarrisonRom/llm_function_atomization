#!/usr/bin/env python3
"""Compute matched pairwise dynamic full/role gradient cosine distributions."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes'
PROTOCOL = ROOT / 'docs/protocols/matched_dynamic_gradient_distribution_v1_1.md'
OPS = ('produce', 'judge', 'choose', 'change')
FOCUS = {'produce': 'answer', 'judge': 'conclusion', 'choose': 'decision', 'change': 'modified_content'}
SEED = 'dynamic-distribution-same-family-source-language-2026-11-18-v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(*items):
    return hashlib.sha256('|'.join((SEED, *items)).encode('utf8')).hexdigest()


def unit(vector):
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm):
        raise ValueError('nonfinite gradient sketch')
    return None if norm <= 1e-20 else arr / norm


def separate_material(left, right):
    a, b = left['meta'], right['meta']
    if (not isinstance(a['group_keys'], list) or not isinstance(b['group_keys'], list)
            or not a['material_sha256'] or not b['material_sha256']):
        raise ValueError('missing source groups or material hashes')
    return (a['pair_id'] != b['pair_id'] and a['material_sha256'] != b['material_sha256']
            and not set(a['group_keys']).intersection(b['group_keys']))


def main():
    queue = json.loads((BASE / 'queue/status.json').read_text(encoding='utf8'))
    analysis_path = BASE / 'analysis_v1_1/summary.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    if queue.get('status') != 'complete' or analysis.get('status') != 'complete_descriptive_not_causal':
        raise ValueError('dynamic probes or calibration are incomplete')
    dest = BASE / 'distribution_v1_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError('existing distribution analysis retained')
    records, result_hashes = {}, {}
    for op in OPS:
        folder = BASE / op
        result_path, prov_path = folder / 'result.json', folder / 'provenance.json'
        result = json.loads(result_path.read_text(encoding='utf8'))
        if (result.get('status') != 'complete_unreviewed_dynamic_probes' or result.get('operation') != op
                or result.get('provenance_sha256') != sha(prov_path)
                or analysis['source_results_sha256'][op] != sha(result_path)):
            raise ValueError('dynamic probe provenance mismatch: ' + op)
        result_hashes[op] = sha(result_path)
        seen = 0
        for path in sorted((folder / 'shards').glob('*.npz')):
            stage = int(path.name.split('_', 1)[0])
            with np.load(path, allow_pickle=False) as ar:
                meta = json.loads(ar['metadata'].tobytes())
                key = (stage, op, meta['pair_id'])
                if key in records or meta['operation'] != op or stage not in (0, 313, 626):
                    raise ValueError('duplicate or invalid dynamic shard')
                roles = ar['role_sketches']
                role_names = [entry['role'] for entry in meta['roles']]
                if roles.shape != (len(role_names), 4096) or len(set(role_names)) != len(role_names):
                    raise ValueError('invalid role sketch shape')
                focus = FOCUS[op]
                focus_vec = unit(roles[role_names.index(focus)]) if focus in role_names else None
                records[key] = {'meta': meta, 'full': unit(ar['full_sketch']), 'focus': focus_vec}
                seen += 1
        if seen != result['records'] or seen != 450:
            raise ValueError('incomplete dynamic shards: ' + op)
    pair_ids = defaultdict(set)
    for stage, op, pair in records:
        meta = records[(stage, op, pair)]['meta']
        pair_ids[(stage, meta['split'], op)].add(pair)
    for stage in (0, 313, 626):
        for split in ('candidate_train', 'candidate_validation'):
            sets = [pair_ids[(stage, split, op)] for op in OPS]
            if any(value != sets[0] for value in sets[1:]):
                raise ValueError('four operations not aligned by material')
    calibration = analysis['calibration']
    joint = analysis['joint_cross_adapter_calibration']
    passed = lambda value: value.get('status') == 'p95_error_at_most_0.05'
    partial.mkdir(parents=True)
    counters, buckets, missing = Counter(), defaultdict(list), Counter()
    pair_path = partial / 'pairs.jsonl'
    with pair_path.open('x', encoding='utf8', newline='\n') as out:
        for stage in (0, 313, 626):
            for split in ('candidate_train', 'candidate_validation'):
                strata = defaultdict(list)
                for pair in pair_ids[(stage, split, OPS[0])]:
                    meta = records[(stage, OPS[0], pair)]['meta']
                    stratum = (meta['task_family'], meta['source_dataset'], meta['language'])
                    for op in OPS[1:]:
                        other = records[(stage, op, pair)]['meta']
                        if (other['task_family'], other['source_dataset'], other['language']) != stratum:
                            raise ValueError('same material provenance mismatch')
                    strata[stratum].append(pair)
                for (family, source, language), pool in sorted(strata.items()):
                    # Keep the same material partners at all three stages so a
                    # stage comparison does not also change pair selection.
                    order = sorted(pool, key=lambda pair: rank(split, family, source, language, pair))
                    for index, pair in enumerate(order):
                        anchor = records[(stage, OPS[0], pair)]
                        next_pair = None
                        for shift in range(1, len(order)):
                            candidate = order[(index + shift) % len(order)]
                            if separate_material(anchor, records[(stage, OPS[0], candidate)]):
                                next_pair = candidate
                                break
                        if next_pair is None:
                            missing[(str(stage), split, family, source, language, 'different_material_partner')] += 1
                        comparisons = [('different_operation_same_material', a, b, pair) for a, b in itertools.combinations(OPS, 2)]
                        if next_pair is not None:
                            comparisons += [('same_operation_different_material', op, op, next_pair) for op in OPS]
                            comparisons += [('different_operation_different_material', a, b, next_pair)
                                            for a, b in itertools.combinations(OPS, 2)]
                        for relation, a, b, target_pair in comparisons:
                            left, right = records[(stage, a, pair)], records[(stage, b, target_pair)]
                            item = {'stage': stage, 'split': split, 'task_family': family, 'source_dataset': source,
                                    'language': language, 'relation': relation, 'operation_a': a, 'operation_b': b,
                                    'pair_id_a': pair, 'pair_id_b': target_pair, 'focus_role_a': FOCUS[a], 'focus_role_b': FOCUS[b]}
                            for kind, calibration_kind in (('full', 'full'), ('focus', 'roles')):
                                key = (str(stage), split, family, source, language, relation, a, b, kind)
                                status = 'ok'
                                if (not passed(calibration[a][calibration_kind]) or not passed(calibration[b][calibration_kind])
                                        or (a != b and not passed(joint[calibration_kind]))):
                                    status = 'calibration_failed_or_unavailable'
                                elif left[kind] is None or right[kind] is None:
                                    status = 'missing_or_zero_gradient'
                                value = float(np.dot(left[kind], right[kind])) if status == 'ok' else None
                                if value is not None and (not np.isfinite(value) or abs(value) > 1.000001):
                                    raise ValueError('invalid cosine')
                                item[kind + '_cosine'] = value
                                item[kind + '_status'] = status
                                counters[(*key, status)] += 1
                                if value is not None:
                                    buckets[key].append(value)
                            out.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    summary = []
    for key in sorted({key[:-1] for key in counters}):
        values = np.asarray(buckets[key], dtype=np.float64)
        statuses = {status: counters[(*key, status)] for status in ('ok', 'calibration_failed_or_unavailable', 'missing_or_zero_gradient')}
        summary.append({'keys': list(key), 'statuses': statuses, 'n': len(values),
                        'mean': float(values.mean()) if len(values) else None,
                        'median': float(np.median(values)) if len(values) else None,
                        'p05': float(np.quantile(values, .05)) if len(values) else None,
                        'p95': float(np.quantile(values, .95)) if len(values) else None})
    report = {'status': 'complete_descriptive_not_causal', 'records': len(records),
              'pairs': sum(1 for _ in pair_path.open(encoding='utf8')), 'summary': summary,
              'missing_partner': [{'keys': list(key), 'count': value} for key, value in sorted(missing.items())],
              'calibration': calibration, 'joint_cross_adapter_calibration': joint,
              'source_results_sha256': result_hashes, 'source_analysis_sha256': sha(analysis_path),
              'pair_sha256': sha(pair_path), 'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(Path(__file__)),
              'selection_seed': SEED, 'focus_roles': FOCUS,
              'limitations': ['Descriptive matched pairs share samples and are not independent observations.',
                  'Per-stage adapters differ after initialization; coordinates are aligned but model states diverge.',
                  'Candidate role labels and references are automatic and not fully human reviewed.',
                  'Per-family, source and language matching leaves some materials without partners.',
                  'Different outputs, labels, formats, and difficulties remain confounders.',
                  'Finite sketch anchors do not guarantee every cosine.',
                  'Probe gradients are eval-mode recomputations, not actual training-mode batch gradients.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('DYNAMIC_DISTRIBUTION_COMPLETE', json.dumps({'records': len(records), 'pairs': report['pairs']}), flush=True)


if __name__ == '__main__':
    main()
