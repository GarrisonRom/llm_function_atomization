#!/usr/bin/env python3
"""Generate and check paired synthetic material for gradient diagnostics."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'docs/research/controlled_function_gradient_protocol_v0_1.md'
OPERATIONS = ('produce', 'judge', 'choose', 'change')
LABELS = ('A', 'B', 'C', 'D')
DOMAINS = ('laboratory readings', 'shipment counts', 'electricity consumption', 'library visitors')
VARIANTS = ('baseline', 'content', 'rename', 'serialization')
FIELDS = ('result', 'evidence', 'reason')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target_and_spans(values, order):
    pieces = ['{']
    spans = {}
    pos = 1
    for index, field in enumerate(order):
        prefix = (', ' if index else '') + json.dumps(field) + ': '
        encoded = json.dumps(values[field], ensure_ascii=False)
        if encoded != '"' + values[field] + '"':
            raise ValueError('escaped field values require explicit offset handling')
        pieces.extend((prefix, encoded))
        start = pos + len(prefix) + 1
        spans[field] = {'start': start, 'end': start + len(values[field])}
        pos += len(prefix) + len(encoded)
    pieces.append('}')
    text = ''.join(pieces)
    if json.loads(text) != values:
        raise ValueError('serialized target differs from fields')
    return text, spans


def make_row(group_index, split, domain, winner, supported, operation, variant):
    top = 50 + group_index * 3
    differences = (6, 12, 18) if variant == 'content' else (7, 14, 21)
    losers = [label for label in LABELS if label != winner]
    values = {winner: top, **{label: top - delta for label, delta in zip(losers, differences, strict=True)}}
    rename = {label: LABELS[(i + 1) % len(LABELS)] if variant == 'rename' else label
              for i, label in enumerate(LABELS)}
    records = [{'id': rename[label], 'value': values[label]} for label in LABELS]
    selected = rename[winner]
    bad_label = rename[losers[0]]
    bad_value = values[losers[0]]
    claim_value = top if supported else top - 1
    record_text = '; '.join(f"{record['id']}={record['value']}" for record in records)
    common = (f'The following are {domain}. Use only these records: {record_text}.\n'
              'Return one JSON object with exactly three string fields: result, evidence, reason. '
              'Fields may appear in any order. The evidence must identify the relevant record and its value.\n')
    good = {'result': selected, 'evidence': f'{selected}={top}', 'reason': f'{top} is the highest value.'}
    if operation == 'produce':
        instruction = common + 'Produce a concise structured summary of the highest-valued record.'
        result = good
    elif operation == 'choose':
        instruction = common + 'Choose the record with the highest value and justify the choice.'
        result = good
    elif operation == 'change':
        draft = {'result': bad_label, 'evidence': f'{bad_label}={bad_value}',
                 'reason': f'{top} is the highest value.'}
        instruction = (common + 'Correct the incorrect field values in this draft, preserving already correct field values: '
                       + json.dumps(draft, ensure_ascii=False))
        result = good
    elif operation == 'judge':
        instruction = (common + f'Judge the claim "{selected} has value {claim_value}" as supported or refuted '
                       'by the records and explain the comparison.')
        result = {'result': 'supported' if supported else 'refuted', 'evidence': f'{selected}={top}',
                  'reason': f'The record says {top}; the claim says {claim_value}.'}
    else:
        raise ValueError('unknown operation')
    order = ('evidence', 'reason', 'result') if variant == 'serialization' else FIELDS
    target, spans = target_and_spans(result, order)
    group = f'group_{group_index:03d}'
    return {
        'sample_id': f'{group}_{operation}_{variant}', 'group_id': group, 'group_keys': [group],
        'split': split, 'operation': operation, 'variant': variant, 'task_kind': 'controlled_record',
        'language': 'en', 'source': {'dataset_id': 'synthetic_controlled_function_gradient_v0_1'},
        'context': {'domain': domain, 'records': records, 'winner': selected, 'claim_value': claim_value,
                    'supported': supported, 'draft': draft if operation == 'change' else None},
        'instruction': instruction, 'target': target, 'spans': spans, 'human_review_status': 'unreviewed',
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rows(rows):
    require(len(rows) == 1024, 'expected 64 groups x 4 operations x 4 variants')
    index = {}
    by_group = collections.defaultdict(list)
    seen_ids = set()
    for row in rows:
        sample_id = row['sample_id']
        require(sample_id not in seen_ids, 'duplicate sample id')
        seen_ids.add(sample_id)
        require(row['operation'] in OPERATIONS and row['variant'] in VARIANTS, 'unknown condition')
        require(row['split'] in ('reference', 'development'), 'unknown split')
        c = row['context']
        records = c['records']
        require(len(records) == 4 and {r['id'] for r in records} == set(LABELS), 'record labels invalid')
        require(all(isinstance(r['value'], int) and not isinstance(r['value'], bool) for r in records), 'invalid values')
        numbers = [r['value'] for r in records]
        require(len(set(numbers)) == 4, 'record values must be unique')
        winner = max(records, key=lambda r: r['value'])
        require(winner['id'] == c['winner'], 'incorrect winner')
        require(c['supported'] == (c['claim_value'] == winner['value']), 'incorrect judge claim')
        expected = {'result': winner['id'], 'evidence': f"{winner['id']}={winner['value']}",
                    'reason': f"{winner['value']} is the highest value."}
        if row['operation'] == 'judge':
            expected = {'result': 'supported' if c['supported'] else 'refuted',
                        'evidence': f"{winner['id']}={winner['value']}",
                        'reason': f"The record says {winner['value']}; the claim says {c['claim_value']}."}
        require(json.loads(row['target']) == expected, 'incorrect target')
        for field in FIELDS:
            span = row['spans'][field]
            require(0 <= span['start'] < span['end'] <= len(row['target']), 'invalid span')
            require(row['target'][span['start']:span['end']] == expected[field], 'span mismatch')
        if row['operation'] == 'change':
            draft = c['draft']
            require(draft['reason'] == expected['reason'] and draft['result'] != expected['result'], 'draft not controlled')
            wrong = next(r for r in records if r['id'] == draft['result'])
            require(draft['evidence'] == f"{wrong['id']}={wrong['value']}", 'draft evidence invalid')
        else:
            require(c['draft'] is None, 'unexpected draft')
        key = (row['group_id'], row['operation'], row['variant'])
        require(key not in index, 'duplicate condition')
        index[key] = row
        by_group[row['group_id']].append(row)
    require(len(by_group) == 64, 'wrong number of groups')
    balance = collections.Counter()
    groups_by_split = collections.defaultdict(set)
    rotation = {x: LABELS[(i + 1) % 4] for i, x in enumerate(LABELS)}
    for group, items in by_group.items():
        require(len(items) == 16 and len({r['split'] for r in items}) == 1, 'group split/size invalid')
        baseline = index[(group, 'produce', 'baseline')]
        c = baseline['context']
        groups_by_split[baseline['split']].add(group)
        balance[(baseline['split'], c['domain'], c['winner'], c['supported'])] += 1
        for variant in VARIANTS:
            p, choose, change = [index[(group, op, variant)]['target'] for op in ('produce', 'choose', 'change')]
            require(p == choose == change, 'shared correct target is not identical')
        for op in OPERATIONS:
            base = index[(group, op, 'baseline')]
            content = index[(group, op, 'content')]
            renamed = index[(group, op, 'rename')]
            serialized = index[(group, op, 'serialization')]
            original = base['context']
            changed = content['context']
            require(base['target'] == content['target'], 'content changed target')
            require(original['domain'] == changed['domain'] and original['winner'] == changed['winner'], 'content identity changed')
            bm = {r['id']: r['value'] for r in original['records']}
            cm = {r['id']: r['value'] for r in changed['records']}
            require(all((bm[k] == cm[k]) == (k == original['winner']) for k in LABELS), 'content perturbation invalid')
            require(renamed['context']['records'] == [{'id': rotation[r['id']], 'value': r['value']} for r in original['records']], 'rename records invalid')
            old_answer, new_answer = json.loads(base['target']), json.loads(renamed['target'])
            require(new_answer['result'] == (old_answer['result'] if op == 'judge' else rotation[old_answer['result']]), 'rename result invalid')
            require(new_answer['evidence'] == rotation[old_answer['evidence'][0]] + old_answer['evidence'][1:], 'rename evidence invalid')
            require(new_answer['reason'] == old_answer['reason'], 'rename reason changed')
            require(serialized['instruction'] == base['instruction'] and serialized['target'] != base['target'], 'serialization intervention invalid')
            require(json.loads(serialized['target']) == json.loads(base['target']), 'serialization semantics changed')
    require(len(groups_by_split['reference']) == len(groups_by_split['development']) == 32, 'wrong group split')
    require(not (groups_by_split['reference'] & groups_by_split['development']), 'group leakage')
    for split in ('reference', 'development'):
        for domain in DOMAINS:
            for winner in LABELS:
                for supported in (False, True):
                    require(balance[(split, domain, winner, supported)] == 1, 'factor balance invalid')
    return {'groups': len(by_group), 'rows': len(rows), 'groups_per_split': {k: len(v) for k, v in groups_by_split.items()},
            'rows_per_split': dict(collections.Counter(r['split'] for r in rows)),
            'rows_per_operation': dict(collections.Counter(r['operation'] for r in rows)),
            'factorial_balance_per_split': 'one per domain x winner x judge support',
            'checks': ['unique winner and labels', 'oracle fields and spans', 'draft preservation',
                       'same-target operation pairs', 'irrelevant-record perturbation', 'consistent rename',
                       'identical input and semantic target for serialization', 'group split and factorial balance']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT / destination
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    rows = []
    group_index = 0
    for split in ('reference', 'development'):
        for domain in DOMAINS:
            for winner in LABELS:
                for supported in (False, True):
                    rows.extend(make_row(group_index, split, domain, winner, supported, op, var)
                                for op in OPERATIONS for var in VARIANTS)
                    group_index += 1
    checks = validate_rows(rows)
    partial.mkdir(parents=True)
    with (partial/'samples.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (partial/'review_worksheet.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in rows:
            if row['variant'] == 'baseline':
                review = {**row, 'human_review': {'status': 'unreviewed', 'reviewer': None,
                          'reference_correct': None, 'evidence_valid': None, 'reason_valid': None,
                          'spans_correct': None, 'notes': None}}
                out.write(json.dumps(review, ensure_ascii=False) + '\n')
    manifest = {'status': 'complete', 'protocol_sha256': sha(PROTOCOL), 'builder_sha256': sha(Path(__file__)),
                'samples_sha256': sha(partial/'samples.jsonl'),
                'review_worksheet_sha256': sha(partial/'review_worksheet.jsonl'),
                'checks': checks, 'human_review': 'all unreviewed',
                'limitations': ['Synthetic English numeric tasks share prompts and templates.',
                                'Different groups are not independent linguistic domains or real-world datasets.',
                                'Automatic logical checks do not constitute independent human review.']}
    (partial/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('CONTROLLED_DATA_COMPLETE', destination, 'rows', len(rows), 'samples_sha256', manifest['samples_sha256'])


if __name__ == '__main__':
    main()
