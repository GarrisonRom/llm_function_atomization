#!/usr/bin/env python3
"""Compare matched random-span and supervised-span training branches."""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/experiments/research_reset_v0_1'
SUP = BASE/'supervised_guided_sft_v0_1'
RAND = BASE/'supervised_random_span_sft_v0_1'
SUP_CROSS = BASE/'supervised_guided_cross_source_v0_1'
RAND_CROSS = BASE/'supervised_random_span_cross_source_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def parse(row):
    if row['parsed_label'] is not None or row['operation'] != 'choose':
        return row['parsed_label']
    match = re.match(r'^@([AB])(?:[\s:.)\-]|$)', row['generated'].strip(), flags=re.I)
    return match.group(1).upper() if match else None


def cross_values(path):
    result = read(path/'result.json')
    rows = [json.loads(line) for line in (path/'per_sample.jsonl').read_text(encoding='utf8').splitlines()]
    if len(rows) != result['n']:
        raise ValueError('cross-source answer count mismatch')
    generated = [r for r in rows if r['generated'] is not None]
    out = {'n': result['n'], 'mean_reference_nll': result['mean_reference_nll']}
    if rows[0]['operation'] in ('choose', 'judge'):
        out['strict_matches_source'] = sum(r['parsed_label'] == r['reference'] for r in generated)
        out['strict_unparsed'] = sum(r['parsed_label'] is None for r in generated)
        out['relaxed_matches_source'] = sum(parse(r) == r['reference'] for r in generated)
        out['relaxed_unparsed'] = sum(parse(r) is None for r in generated)
        counts = Counter((r['reference'], parse(r)) for r in generated)
        out['relaxed_confusion'] = [{'source_label': k[0], 'parsed': k[1], 'count': v}
                                     for k, v in sorted(counts.items(), key=lambda x:(x[0][0],str(x[0][1])))]
    return out, rows


def main():
    if (SUP_CROSS/'development_samples.jsonl').read_bytes() != (RAND_CROSS/'development_samples.jsonl').read_bytes():
        raise ValueError('cross-source inputs differ')
    selection = read(RAND/'direction_selection.json')
    output = {}
    for op in OPS:
        def local(root, arm):
            result = read(root/'arms'/op/arm/'result.json')
            rows = result['evaluation'][op]['per_answer']
            mapping = {r['sample_id']: float(r['nll']) for r in rows}
            if len(mapping) != len(rows): raise ValueError('duplicate sample id')
            return mapping
        baseline = local(SUP, 'ordinary_sft')
        supervised = local(SUP, 'supervised_direction')
        random_span = local(RAND, 'random_span_direction')
        if set(baseline) != set(supervised) or set(baseline) != set(random_span):
            raise ValueError('same-source samples differ')
        sc, srows = cross_values(SUP_CROSS/'arms'/op/'supervised_direction')
        rc, rrows = cross_values(RAND_CROSS/'arms'/op/'random_span_direction')
        if [r['sample_id'] for r in srows] != [r['sample_id'] for r in rrows]:
            raise ValueError('cross-source result sample ordering differs')
        mean = lambda m: sum(m.values())/len(m)
        output[op] = {'same_source': {'n': len(baseline), 'ordinary_nll': mean(baseline),
                       'supervised_nll': mean(supervised), 'random_span_nll': mean(random_span),
                       'random_minus_supervised': sum(random_span[k]-supervised[k] for k in baseline)/len(baseline)},
                      'cross_source': {'supervised': sc, 'random_span': rc},
                      'direction_cosine': selection['cosine_to_supervised_direction'][op]}
    print(json.dumps({'status': 'exploratory', 'results': output,
       'limitations': ['one random span selection and one train seed', 'labels and reasons not independently verified',
                       'cross-source tasks and prompts also differ', 'NLL and prefix labels are not full task evaluation',
                       'random spans overlap substantially with supervised spans at the token level']},
       ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
