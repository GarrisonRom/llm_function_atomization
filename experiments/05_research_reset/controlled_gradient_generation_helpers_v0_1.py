#!/usr/bin/env python3
"""Pure selection and strict-reference scoring for controlled generation."""
from __future__ import annotations

import collections
import json

import build_controlled_function_gradient_v0_1 as build

PERMUTATION = (0, 1, 3, 2)


def choose_material(rows):
    baseline = [row for row in rows if row['variant'] == 'baseline']
    groups = collections.defaultdict(dict)
    for row in baseline:
        if row['operation'] in groups[row['group_id']]:
            raise ValueError('duplicate group operation')
        groups[row['group_id']][row['operation']] = row
    if len(groups) != 64 or any(set(item) != set(build.OPERATIONS) for item in groups.values()):
        raise ValueError('group operation coverage invalid')
    keyed = {}
    for group_id, operations in groups.items():
        first = operations['produce']
        c = first['context']
        di = build.DOMAINS.index(c['domain'])
        wi = build.LABELS.index(c['winner'])
        si = int(c['supported'])
        key = (first['split'], di, wi, si)
        if key in keyed:
            raise ValueError('duplicate factorial cell')
        keyed[key] = group_id
    refs = []
    update = []
    probes = []
    for (split, di, wi, si), group_id in sorted(keyed.items()):
        selected = (di+wi+si) % 2 == 0
        if split == 'reference':
            (refs if selected else update).append(group_id)
        elif split == 'development' and selected:
            probes.append(group_id)
    if (len(refs), len(update), len(probes)) != (16, 16, 16):
        raise ValueError('incorrect selection sizes')
    if len(set(refs) | set(update) | set(probes)) != 48:
        raise ValueError('group leakage')
    batches = []
    for k in range(4):
        chosen = []
        for di in range(4):
            wi = (PERMUTATION[di]+k) % 4
            matches = [keyed[('reference', di, wi, si)] for si in (0, 1)
                       if keyed[('reference', di, wi, si)] in update]
            if len(matches) != 1:
                raise ValueError('cannot form a balanced update batch')
            chosen.append(matches[0])
        cells = [groups[group]['produce']['context'] for group in chosen]
        if (len({c['domain'] for c in cells}) != 4 or len({c['winner'] for c in cells}) != 4
                or sum(c['supported'] for c in cells) != 2):
            raise ValueError('unbalanced update batch')
        batches.append(chosen)
    if set(sum(batches, [])) != set(update) or len(set(sum(batches, []))) != 16:
        raise ValueError('update batches overlap or omit groups')
    return {'groups': groups, 'reference_groups': refs, 'update_groups': update,
            'update_batches': batches, 'probe_groups': probes}


def object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def score(row, text):
    try:
        parsed = json.loads(text, object_pairs_hook=object_without_duplicate_keys)
        valid = isinstance(parsed, dict) and set(parsed) == set(build.FIELDS) and all(
            isinstance(parsed[field], str) for field in build.FIELDS)
    except (ValueError, TypeError):
        parsed, valid = None, False
    output = {'format_valid': valid, 'result_exact': None, 'evidence_exact': None,
              'reason_exact': None, 'strict_reference_match': False}
    if valid:
        target = json.loads(row['target'], object_pairs_hook=object_without_duplicate_keys)
        for field in build.FIELDS:
            output[field+'_exact'] = parsed[field].strip().casefold() == target[field].strip().casefold()
        output['strict_reference_match'] = all(output[field+'_exact'] for field in build.FIELDS)
    return output
