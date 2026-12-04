#!/usr/bin/env python3
"""Save three source-anchored assistant observations without accepting examples."""
from pathlib import Path
import gzip
import json


BASE = Path(__file__).resolve().parents[1] / 'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1'
SOURCE = BASE / 'review_queue.jsonl.gz'
DEST = BASE / 'assistant_followup_observations_v0_1.jsonl'
ITEMS = {
    'helpsteer3:edit/train:1142:change': {
        'input_quotes': ['i want offset from the beginning of the line, not file'],
        'reference_quotes': ['However, this position is global in the file and not line-specific.'],
        'observation': 'The user asks for an offset from the start of each line. The edited reference itself says its position is global to the file. The reference therefore does not meet that visible request; retain for independent review rather than using as a correct edit.',
        'assessment': 'apparent_reference_task_conflict_review_needed',
    },
    'v010:anli:c7383151623024dba8e731f2': {
        'input_quotes': ['paid down the debt of this country', 'the debt was paid and the budget was entirely balanced out'],
        'reference_quotes': ['entailment', 'There was no clarity on if the debt was paid up'],
        'observation': 'For item s2, the supplied passage says the debt was paid down, whereas the statement says it was paid. The entailment label and the accompanying reason about lack of clarity need independent semantic review. This observation does not prove what the original annotator intended.',
        'assessment': 'label_rationale_and_evidence_tension_review_needed',
    },
    'oasst1:train:456a8676-e188-46b9-8171-933585b708c6': {
        'input_quotes': ['Make an ordered list and describe the pros and cons for each one.'],
        'reference_quotes': ['It can only be used for binary classification problems'],
        'observation': 'The reference claims logistic regression only handles binary classification. Multinomial logistic regression is a counterexample. The answer needs subject-matter review; the broader issue of whether comparison alone counts as Choose remains a labeling decision.',
        'assessment': 'apparent_factual_error_review_needed',
    },
}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


found = {}
with gzip.open(SOURCE, 'rt', encoding='utf8') as stream:
    for line in stream:
        row = json.loads(line)
        sid = row['sample_id']
        if sid not in ITEMS:
            continue
        if sid in found:
            raise ValueError('duplicate sample ID')
        record = row['original_record']
        target = record.get('target') if 'target' in record else record.get('reference')
        sources = list(strings(record.get('input')))
        refs = list(strings(target))
        item = ITEMS[sid]
        if not all(any(q in s for s in sources) for q in item['input_quotes']):
            raise ValueError('missing input quote: ' + sid)
        if not all(any(q in s for s in refs) for q in item['reference_quotes']):
            raise ValueError('missing reference quote: ' + sid)
        found[sid] = {
            'sample_id': sid,
            'source_pool': row['stratum']['pool'],
            'source_dataset': row['stratum']['source_dataset'],
            'operation_or_unverified_hint': row['stratum']['operation_or_hint'],
            'review_status': 'assistant_single_pass_not_human_not_final',
            'reviewer': 'current_assistant',
            **item,
        }
if set(found) != set(ITEMS):
    raise ValueError('one or more samples not found')
with DEST.open('x', encoding='utf8', newline='\n') as out:
    for sid in sorted(found):
        out.write(json.dumps(found[sid], ensure_ascii=False, sort_keys=True) + '\n')
print('ANCHORED_ASSISTANT_OBSERVATIONS', len(found), flush=True)
