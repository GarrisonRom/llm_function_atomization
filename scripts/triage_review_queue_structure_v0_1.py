#!/usr/bin/env python3
"""Flag auditable structure issues in an existing training-side review queue.

This is not a semantic quality classifier and does not approve, reject, alter,
or split any training example. Counts apply to the source-stratified queue only.
"""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import sys


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1'
QUEUE = BASE / 'review_queue.jsonl.gz'
SUMMARY = BASE / 'summary.json'
OUT = BASE / 'structure_triage_v0_1'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def replacement_paths(value, path):
    if isinstance(value, str):
        if '\ufffd' in value:
            yield path
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from replacement_paths(child, path + '[' + str(index) + ']')
    elif isinstance(value, dict):
        for name, child in value.items():
            yield from replacement_paths(child, path + '.' + str(name))


def text_missing(value):
    return value is None or (isinstance(value, str) and not value.strip()) or (
        isinstance(value, (dict, list)) and not value)


def recorded_group_keys(record):
    keys = record.get('group_keys') or []
    if not isinstance(keys, list):
        raise ValueError('group_keys must be a list')
    if record.get('context_group'):
        keys = keys + [record['context_group']]
    if not all(isinstance(key, str) and key for key in keys):
        raise ValueError('group keys must be nonempty strings')
    return sorted(set(keys))


def main():
    expected = json.loads(SUMMARY.read_text(encoding='utf8'))
    queue_sha = digest(QUEUE)
    if queue_sha != expected['queue_sha256']:
        raise ValueError('review queue checksum differs from inventory summary')
    if OUT.exists():
        raise FileExistsError('refusing to overwrite existing audit output')

    groups = defaultdict(list)
    by_id = set()
    flags = []
    counts = Counter()
    by_pool = Counter()
    source_task = Counter()
    with gzip.open(QUEUE, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            record, stratum = row['original_record'], row['stratum']
            sid, pool = row['sample_id'], stratum['pool']
            if sid in by_id:
                raise ValueError('duplicate sample ID in queue: ' + sid)
            by_id.add(sid)
            counts['queue_records'] += 1
            by_pool[pool] += 1
            source_task[(pool, stratum['operation_or_hint'], stratum['source_dataset'],
                         stratum['task_or_source_category'])] += 1
            for key in recorded_group_keys(record):
                groups[key].append((pool, sid))

            ref_name = 'target' if 'target' in record else 'reference'
            visible = {'input': record.get('input'), ref_name: record.get(ref_name)}
            paths = [p for name, value in visible.items()
                     for p in replacement_paths(value, 'original_record.' + name)]
            if paths:
                counts['records_with_replacement_character'] += 1
                flags.append({'flag': 'replacement_character_in_input_or_reference',
                              'sample_id': sid, 'pool': pool, 'paths': paths})
            if text_missing(visible[ref_name]):
                counts['records_with_empty_or_absent_target_field'] += 1
                flags.append({'flag': 'empty_or_absent_target_field', 'sample_id': sid,
                              'pool': pool, 'target_field': ref_name,
                              'reference_type': stratum['reference_type']})

    if counts['queue_records'] != expected['review_queue_count']:
        raise ValueError('queue count differs from inventory summary')
    cross_pool_groups = 0
    cross_pool_records = set()
    for key, members in sorted(groups.items()):
        pools = sorted({pool for pool, _ in members})
        if len(pools) < 2:
            continue
        cross_pool_groups += 1
        cross_pool_records.update(sid for _, sid in members)
        flags.append({'flag': 'recorded_group_key_shared_between_pools',
                      'recorded_group_key': key,
                      'members': [{'pool': pool, 'sample_id': sid}
                                  for pool, sid in sorted(set(members))]})
    counts['exact_recorded_keys_shared_between_pools'] = cross_pool_groups
    counts['records_in_cross_pool_shared_keys'] = len(cross_pool_records)

    result = {
        'status': 'structural_triage_only_not_semantic_review',
        'input_queue_sha256': queue_sha,
        'script_sha256': digest(Path(__file__).resolve()),
        'counts': dict(sorted(counts.items())),
        'records_by_pool': dict(sorted(by_pool.items())),
        'queue_source_task_counts': [
            {'pool': k[0], 'operation_or_hint': k[1], 'source_dataset': k[2],
             'task_or_source_category': k[3], 'records': v}
            for k, v in sorted(source_task.items())],
        'limits': [
            'Only the stratified review queue was scanned; no population error rates can be inferred.',
            'U+FFFD is a literal replacement-character signal and can be intentional.',
            'Empty reference fields may be expected for unlinked or multi-annotation records.',
            'Shared group keys signal a grouping relationship, not necessarily duplicate answers or split leakage.',
            'The reverse is not guaranteed: different keys can still represent related materials.',
            'None of these checks evaluates semantic correctness, task suitability, rights, or data independence.',
        ],
    }
    OUT.mkdir(parents=False, exist_ok=False)
    with (OUT / 'flags.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for item in flags:
            stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n')
    with (OUT / 'summary.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'output': str(OUT), 'counts': result['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
