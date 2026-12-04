#!/usr/bin/env python3
"""Audit all matched records, exact material overlap and stratified examples.

This is a data acceptance audit, not human review or a semantic oracle. It does
not access final-test answers. Outputs are immutable and report limitations.
"""
from __future__ import annotations

from array import array
import collections
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.deps/pyarrow').exists():
    sys.path.insert(0, str(ROOT / '.deps/pyarrow'))
import pyarrow.parquet as pq

DATASET = ROOT / 'data/processed/function_gradient_matched/v1.1'
OUTPUT = ROOT / 'outputs/data_audits/function_gradient_matched_v1_1'
OPERATIONS = ('produce', 'judge', 'choose', 'change')
SPLITS = ('candidate_train', 'candidate_validation')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def sorted_counts(counter):
    return [{'keys': list(k), 'count': v} for k, v in sorted(counter.items())]


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    at = lambda q: ordered[round((len(ordered) - 1) * q)]
    return {'count': len(ordered), 'mean': round(sum(ordered) / len(ordered), 2),
            'p10': at(.1), 'median': at(.5), 'p90': at(.9), 'p99': at(.99),
            'max': ordered[-1]}


def main():
    manifest = json.loads((DATASET / 'manifest.json').read_text(encoding='utf8'))
    if manifest['version'] != 'v1.1' or manifest['status'] != 'built_rule_checked_candidate_not_human_reviewed':
        raise ValueError('unexpected dataset version or status')
    partial = OUTPUT.with_name(OUTPUT.name + '.partial')
    if OUTPUT.exists() or partial.exists():
        raise FileExistsError(OUTPUT)
    partial.mkdir(parents=True)

    pair_state, materials, group_masks = {}, {}, {}
    counts, sources, licenses = collections.Counter(), collections.Counter(), collections.Counter()
    languages, roles, labels = collections.Counter(), collections.Counter(), collections.Counter()
    lengths = collections.defaultdict(lambda: {'prompt': array('I'), 'target': array('I')})
    failures, samples, file_checks = [], {}, {}
    expected_types = {
        ('synthetic_python_repair', 'produce'): 'restricted_ast_generated_code_io',
        ('synthetic_python_repair', 'judge'): 'restricted_ast_code_judgment',
        ('synthetic_python_repair', 'choose'): 'restricted_ast_code_choice',
        ('synthetic_python_repair', 'change'): 'restricted_ast_generated_code_io',
        ('chinese_counterfactual_edit', 'produce'): 'exact_string_extraction',
        ('chinese_counterfactual_edit', 'judge'): 'exact_replacement_value_judgment',
        ('chinese_counterfactual_edit', 'choose'): 'exact_replacement_value_choice',
        ('chinese_counterfactual_edit', 'change'): 'exact_replacement',
    }

    def fail(row, message):
        if len(failures) < 100:
            failures.append({'sample_id': row.get('sample_id'), 'reason': message})
        failures_count[0] += 1

    failures_count = [0]
    columns = ['sample_id', 'pair_id', 'parent_sample_id', 'parent_version', 'split', 'operation',
               'task_family', 'language', 'instruction_language', 'source_dataset', 'source_license',
               'source_rights_review', 'group_keys', 'material_sha256', 'prompt', 'target',
               'input_spans', 'output_spans', 'verifier_json', 'review_status']

    for split in SPLITS:
        for op_index, op in enumerate(OPERATIONS):
            rel = f'{split}/{op}.parquet'
            path = DATASET / rel
            entry = manifest['files'][rel]
            actual_hash = sha256(path)
            parquet = pq.ParquetFile(path)
            file_checks[rel] = {'rows': parquet.metadata.num_rows, 'sha256_matches': actual_hash == entry['sha256'],
                                'row_count_matches': parquet.metadata.num_rows == entry['rows']}
            if not all((file_checks[rel]['sha256_matches'], file_checks[rel]['row_count_matches'])):
                raise ValueError('parquet checksum or row count mismatch ' + rel)
            for batch in parquet.iter_batches(batch_size=1024, columns=columns):
                for row in batch.to_pylist():
                    family, pair = row['task_family'], row['pair_id']
                    if row['split'] != split or row['operation'] != op or row['sample_id'] != pair + ':' + op:
                        fail(row, 'partition or sample identity mismatch')
                    if row['review_status'] != 'unreviewed':
                        fail(row, 'unexpected review status')
                    identity = (split, row['parent_version'], row['parent_sample_id'], family,
                                row['material_sha256'], tuple(row['group_keys'] or []))
                    prior = pair_state.get(pair)
                    if prior is None:
                        pair_state[pair] = [identity, 1 << op_index]
                    elif prior[0] != identity or prior[1] & (1 << op_index):
                        fail(row, 'pair provenance mismatch or repeated operation')
                    else:
                        prior[1] |= 1 << op_index

                    counts[(split, op, family)] += 1
                    lengths[(split, op)]['prompt'].append(len(row['prompt']))
                    lengths[(split, op)]['target'].append(len(row['target']))
                    for field, key in (('prompt', 'input_spans'), ('target', 'output_spans')):
                        cursor = 0
                        for span in row[key] or []:
                            if span['field'] != field or span['start'] != cursor or not cursor < span['end'] <= len(row[field]):
                                fail(row, 'invalid ' + key)
                                break
                            if field == 'target':
                                roles[(split, op, span['role'])] += span['end'] - span['start']
                            cursor = span['end']
                        if cursor != len(row[field]):
                            fail(row, 'incomplete ' + key)

                    verifier = json.loads(row['verifier_json'])
                    expected_type = expected_types.get((family, op))
                    if expected_type and verifier.get('type') != expected_type:
                        fail(row, 'operation verifier type mismatch')
                    if family == 'synthetic_constraint_table' and op == 'judge':
                        claims = verifier['claims']
                        if len(claims) != 4 or len({(c['candidate'], c['field']) for c in claims}) != 4:
                            fail(row, 'table claims do not cover four distinct fields')
                        for claim in claims:
                            value = 'null' if claim['observed'] is None else str(claim['observed'])
                            evidence = f"{claim['candidate']}.{claim['field']}={value}"
                            if evidence not in row['target']:
                                fail(row, 'table evidence inconsistent with verifier')
                            labels[(split, family, claim['conclusion'])] += 1
                        if '=None' in row['prompt'] or '=None' in row['target']:
                            fail(row, 'table missing-value representation mismatch')
                    if op == 'judge' and family != 'synthetic_constraint_table':
                        try:
                            verdict = json.loads(row['target'])['verdict']
                            labels[(split, family, verdict)] += 1
                        except (KeyError, ValueError, TypeError):
                            fail(row, 'invalid judge target')

                    if op == 'produce':
                        sources[(split, family, row['source_dataset'])] += 1
                        licenses[(split, row['source_dataset'], row['source_license'], row['source_rights_review'])] += 1
                        languages[(split, family, row['language'], row['instruction_language'])] += 1
                        split_bit = 1 if split == 'candidate_train' else 2
                        for group in row['group_keys'] or []:
                            group_masks[group] = group_masks.get(group, 0) | split_bit
                        material = materials.setdefault(row['material_sha256'], {'mask': 0, 'family': family,
                                                                                  'train': 0, 'validation': 0,
                                                                                  'example_ids': []})
                        material['mask'] |= split_bit
                        material['train' if split_bit == 1 else 'validation'] += 1
                        if len(material['example_ids']) < 3:
                            material['example_ids'].append(row['sample_id'])

                    # Fixed hash selection, one example per stratum, is reproducible but not human review.
                    stratum = (split, family, row['language'], op)
                    rank = hashlib.sha256(('audit-v1.1|' + row['sample_id']).encode('utf8')).hexdigest()
                    if stratum not in samples or rank < samples[stratum][0]:
                        samples[stratum] = (rank, row)
            print('AUDIT_PARTITION', rel, parquet.metadata.num_rows, flush=True)

    incomplete = sum(state[1] != 15 for state in pair_state.values())
    group_overlap = sum(mask == 3 for mask in group_masks.values())
    cross_material = [(h, m) for h, m in materials.items() if m['mask'] == 3]
    by_family_overlap = collections.Counter(m['family'] for _, m in cross_material)
    if incomplete or group_overlap or len(pair_state) != manifest['matched_groups']:
        failures_count[0] += incomplete + group_overlap + int(len(pair_state) != manifest['matched_groups'])
    review_path = partial / 'stratified_examples.jsonl'
    with review_path.open('x', encoding='utf8', newline='\n') as f:
        for key in sorted(samples):
            f.write(json.dumps(samples[key][1], ensure_ascii=False) + '\n')
    overlap_path = partial / 'cross_split_exact_materials.jsonl'
    with overlap_path.open('x', encoding='utf8', newline='\n') as f:
        for digest, item in sorted(cross_material):
            f.write(json.dumps({'material_sha256': digest, **item}, ensure_ascii=False) + '\n')
    report = {
        'dataset_version': manifest['version'],
        'status': 'completed_with_integrity_failures' if failures_count[0] else 'completed_automatic_checks_only',
        'manifest_sha256': sha256(DATASET / 'manifest.json'),
        'file_checks': file_checks, 'matched_groups': len(pair_state), 'incomplete_groups': incomplete,
        'known_source_group_cross_split_count': group_overlap,
        'exact_material_cross_split': {'distinct_materials': len(cross_material),
                                       'train_groups': sum(m['train'] for _, m in cross_material),
                                       'validation_groups': sum(m['validation'] for _, m in cross_material),
                                       'distinct_by_family': dict(by_family_overlap),
                                       'definition': 'hash of builder-defined material, which differs by task family'},
        'failures_count': failures_count[0], 'first_failures': failures,
        'rows_by_split_operation_family': sorted_counts(counts),
        'groups_by_split_family_source': sorted_counts(sources),
        'groups_by_split_source_declared_license_and_rights_status': sorted_counts(licenses),
        'groups_by_split_family_material_and_instruction_language': sorted_counts(languages),
        'judge_labels_or_claim_labels': sorted_counts(labels),
        'output_character_counts_by_role': sorted_counts(roles),
        'character_lengths': [{'keys': list(key), 'prompt': percentiles(value['prompt']),
                               'target': percentiles(value['target'])} for key, value in sorted(lengths.items())],
        'sample_file': {'path': review_path.name, 'examples': len(samples), 'sha256': sha256(review_path)},
        'overlap_file': {'path': overlap_path.name, 'sha256': sha256(overlap_path)},
        'limitations': ['Automatic source labels and span labels are not human-reviewed.',
                        'Material hashes detect only exact builder-defined duplicates; paraphrases, translations and pretraining exposure remain unchecked.',
                        'Existing final-test requests lack group keys; final-test group isolation has not been independently established.',
                        'A validation split is not a final held-out test.',
                        'Token spans require tokenizer offset mapping; character counts are not token counts.'],
    }
    (partial / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, OUTPUT)
    print('AUDIT_COMPLETE', json.dumps({k: report[k] for k in ('status', 'matched_groups', 'incomplete_groups',
                              'known_source_group_cross_split_count', 'exact_material_cross_split',
                              'failures_count')}, ensure_ascii=False), flush=True)
    if failures_count[0]:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
