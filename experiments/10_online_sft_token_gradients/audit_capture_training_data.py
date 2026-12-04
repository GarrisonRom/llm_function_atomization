#!/usr/bin/env python3
"""Audit answer length and literal prompt overlap in the selected SFT data.

This intentionally reports literal containment only. It does not classify
copies as invalid or claim that lack of a literal match proves non-leakage.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import statistics


ROOT = Path.cwd()
RUN = ROOT / 'outputs/experiments/research_reset_v0_1/online_sft_token_gradients_v0_1'
DATA = ROOT / 'outputs/experiments/research_reset_v0_1/functional_skill_composition_v0_1/data'
OPS = ('produce', 'judge', 'choose', 'change')


def main():
    plan = json.loads((RUN / 'plan.json').read_text(encoding='utf8'))
    selected = {v['sample_id'] for group in plan['groups'] for v in group['views']}
    if len(selected) != plan['total_sequences']:
        raise ValueError('Duplicate or inconsistent selected IDs')
    counters = defaultdict(Counter)
    lengths = defaultdict(list)
    languages = Counter()
    found = set()
    for operation in OPS:
        with gzip.open(DATA / f'train_{operation}.jsonl.gz', 'rt', encoding='utf8') as source:
            for line in source:
                row = json.loads(line)
                if row['sample_id'] not in selected:
                    continue
                if row['sample_id'] in found or row['operation'] != operation:
                    raise ValueError('Duplicate sample or wrong operation')
                found.add(row['sample_id'])
                target = row['target'].strip()
                literal = bool(target and target in row['prompt'])
                n = len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length']
                family = row['task_family']
                languages[row['language']] += 1
                for key in ('all', operation, operation + '/' + family):
                    counters[key]['sample_count'] += 1
                    counters[key]['target_literal_in_prompt_count'] += int(literal)
                    counters[key]['target_at_most_20_tokens_count'] += int(n <= 20)
                    lengths[key].append(n)
    if found != selected:
        raise ValueError('Missing selected samples: ' + str(len(selected - found)))
    buckets = {}
    for key, count in sorted(counters.items()):
        buckets[key] = {**dict(count), 'target_token_median': statistics.median(lengths[key]),
                        'target_token_min': min(lengths[key]), 'target_token_max': max(lengths[key])}
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'definition': 'Target after surrounding whitespace removal occurs as a literal substring in prompt; target length includes EOS.',
        'limitations': ['Literal substring presence is not itself proof of invalidity or leakage.',
                        'Literal substring absence does not exclude reworded or partial overlap.',
                        'Long reference output is not itself evidence of a meaningful process.'],
        'source_provenance': plan['source_provenance'],
        'sample_counts_by_language': dict(sorted(languages.items())),
        'buckets': buckets,
    }
    destination = RUN / 'analysis/data_audit'
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'selected_data_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('DATA_AUDIT', json.dumps({'all': buckets['all'],
                                  'by_operation': {op: buckets[op] for op in OPS},
                                  'languages': report['sample_counts_by_language']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
