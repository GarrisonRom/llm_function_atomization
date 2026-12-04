#!/usr/bin/env python3
"""Independently check published counterbalanced candidate files and source alignment."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for dep in (ROOT / '.deps/pyarrow', ROOT / 'scripts'):
    if dep.exists():
        sys.path.insert(0, str(dep))
import pyarrow.parquet as pq
import safe_code_verifier_v0_10 as safe_code

SOURCE = ROOT / 'data/processed/function_gradient_matched/v1.1'
DATA = ROOT / 'data/processed/function_gradient_matched/counterbalanced_controls_v1.1'
DESTINATION = ROOT / 'outputs/data_audits/function_gradient_counterbalanced_controls_v1_1'
FAMILIES = {'reading_qa_exact_control', 'synthetic_python_repair', 'chinese_counterfactual_edit'}
SPLITS = ('candidate_train', 'candidate_validation')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def span_parts(text, spans, field):
    result, cursor = [], 0
    for span in spans:
        start, end = span['start'], span['end']
        check(span['field'] == field and start == cursor and start < end <= len(text), 'invalid ' + field + ' spans')
        result.append((span['role'], text[start:end]))
        cursor = end
    check(cursor == len(text), 'incomplete ' + field + ' coverage')
    return result


def single_part(items, role):
    matches = [text for name, text in items if name == role]
    check(len(matches) == 1, 'expected one role: ' + role)
    return matches[0]


def validate_unchanged(row, parent, variable_role):
    fields = ('pair_id', 'parent_sample_id', 'parent_version', 'split', 'operation', 'task_family', 'task_variant',
              'instruction_variant', 'instruction_language', 'domain', 'language', 'source_dataset', 'source_revision',
              'source_url', 'source_file', 'source_record_id', 'source_license', 'source_rights_review',
              'source_metadata_json', 'group_keys', 'material_sha256', 'reference_json')
    for field in fields:
        check(row[field] == parent[field], 'changed inherited field: ' + field)
    check(row['parent_matched_sample_id'] == parent['sample_id'] and row['review_status'] == 'unreviewed'
          and row['control_version'] == 'v1.1', 'invalid provenance')
    check(row['sample_id'] == parent['sample_id'] + ':counterbalanced:' + row['intervention_value'],
          'invalid derived sample ID')
    p0 = span_parts(parent['prompt'], parent['input_spans'], 'prompt')
    p1 = span_parts(row['prompt'], row['input_spans'], 'prompt')
    span_parts(row['target'], row['output_spans'], 'target')
    check([name for name, _ in p0] == [name for name, _ in p1], 'input role order changed')
    check([(role, text) for role, text in p0 if role != variable_role]
          == [(role, text) for role, text in p1 if role != variable_role], 'uncontrolled prompt change')
    return p1


def evaluate_pair(parent_j, parent_c, judges, choices):
    family = parent_j['task_family']
    check(parent_j['pair_id'] == parent_c['pair_id'] and parent_c['task_family'] == family,
          'source Judge/Choose mismatch')
    check([r['intervention_value'] for r in judges] == ['valid', 'invalid']
          and [r['intervention_value'] for r in choices] == ['A', 'B'], 'control conditions incomplete')
    reference = json.loads(parent_j['reference_json'])
    original_choose = json.loads(parent_c['verifier_json'])
    if family == 'reading_qa_exact_control':
        good = reference['answer']
        old_options = dict(original_choose['candidates'])
    elif family == 'chinese_counterfactual_edit':
        good = reference['replacement']
        old_options = original_choose['candidates_by_id']
    else:
        good = reference['corrected_code']
        old_options = original_choose['candidates_by_id']
    check(set(old_options) == {'A', 'B'} and good in old_options.values(), 'invalid source candidates')
    others = [value for value in old_options.values() if value != good]
    check(len(others) == 1, 'invalid distractor')
    bad = others[0]
    expected_verdicts = {'reading_qa_exact_control': ('present', 'absent'),
                         'synthetic_python_repair': ('pass', 'fail'),
                         'chinese_counterfactual_edit': ('match', 'mismatch')}[family]

    for index, row in enumerate(judges):
        check(row['intervention_factor'] == 'judge_candidate_validity', 'wrong judge factor')
        prompt = validate_unchanged(row, parent_j, 'candidate_response')
        target, verifier = json.loads(row['target']), json.loads(row['verifier_json'])
        proposal = good if index == 0 else bad
        check(target['verdict'] == expected_verdicts[index], 'judge target disagrees with intervention')
        if family == 'reading_qa_exact_control':
            material = single_part(prompt, 'material')
            check(material.startswith('Passage:\n') and material.endswith('\n'), 'invalid passage')
            passage = material[len('Passage:\n'):-1]
            present = proposal in passage
            check(present == (index == 0) and verifier['proposed'] == proposal and verifier['present'] == present
                  and verifier['first_start_char'] == (passage.find(proposal) if present else None)
                  and target['evidence'] == (proposal if present else 'not present in passage')
                  and single_part(prompt, 'candidate_response') == 'Proposed answer: ' + proposal + '\n',
                  'reading judge verification failed')
        elif family == 'chinese_counterfactual_edit':
            check(bad == reference['old'] and verifier['proposed'] == proposal and verifier['replacement'] == good
                  and verifier['expected_verdict'] == expected_verdicts[index] and target['reference'] == good
                  and single_part(prompt, 'candidate_response') == '建议替换值 / Proposed: ' + proposal + '\n',
                  'edit judge verification failed')
        else:
            result = safe_code.verify(proposal, verifier['public_tests'])
            first = next((i for i, item in enumerate(result['results']) if not item['passed']), None)
            if first is None:
                evidence = f"{result['passed']}/{result['total']} supplied cases passed"
            else:
                test = verifier['public_tests'][first]
                evidence = json.dumps({'args': test['args'], 'expected': test['expected'],
                                       'actual': result['results'][first]['actual']},
                                      ensure_ascii=False, separators=(',', ':'), sort_keys=True)
            check(result['all_passed'] == (index == 0) and verifier['proposed_code'] == proposal
                  and verifier['expected_verdict'] == expected_verdicts[index]
                  and verifier['expected_evidence'] == evidence and target['evidence'] == evidence
                  and single_part(prompt, 'candidate_response') == 'Implementation:\n' + proposal + '\n',
                  'code judge verification failed')
    for row in choices:
        check(row['intervention_factor'] == 'choose_correct_position', 'wrong choose factor')
        prompt = validate_unchanged(row, parent_c, 'candidates')
        target, verifier = json.loads(row['target']), json.loads(row['verifier_json'])
        options = (dict(verifier['candidates']) if family == 'reading_qa_exact_control'
                   else verifier['candidates_by_id'])
        position = row['intervention_value']
        check(set(options) == {'A', 'B'} and options[position] == good
              and options['B' if position == 'A' else 'A'] == bad and target['choice'] == position,
              'choose answer or options mismatch')
        prefix = ':\n' if family == 'synthetic_python_repair' else ': '
        expected = ''.join(k + prefix + options[k] + '\n' for k in ('A', 'B'))
        check(single_part(prompt, 'candidates') == expected, 'choose prompt mismatch')
        if family == 'reading_qa_exact_control':
            check(target['answer'] == good and verifier['accepted'] == good, 'reading choose reference mismatch')
        elif family == 'chinese_counterfactual_edit':
            check(target['replacement'] == good and verifier['replacement'] == good
                  and verifier['expected_choice'] == position, 'edit choose reference mismatch')
        else:
            check(verifier['expected_choice'] == position
                  and verifier['public_tests'] == original_choose['public_tests'], 'code choose reference mismatch')


def main():
    started = time.monotonic()
    manifest_path = DATA / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    check(manifest['status'] == 'complete_rule_checked_candidates_unreviewed'
          and manifest['source_manifest_sha256'] == sha(SOURCE / 'manifest.json'), 'manifest mismatch')
    partial = DESTINATION.with_name(DESTINATION.name + '.partial')
    if DESTINATION.exists() or partial.exists():
        raise FileExistsError(DESTINATION)
    source_manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    totals, material_sets, group_sets = Counter(), {}, {}
    for split in SPLITS:
        for op in ('judge', 'choose'):
            rel = f'{split}/{op}.parquet'
            check(sha(DATA / rel) == manifest['files'][rel]['sha256'], 'derived file hash mismatch: ' + rel)
            check(sha(SOURCE / rel) == source_manifest['files'][rel]['sha256'], 'source file hash mismatch: ' + rel)
        source_j, source_c = rows(SOURCE / split / 'judge.parquet'), rows(SOURCE / split / 'choose.parquet')
        derived_j, derived_c = rows(DATA / split / 'judge.parquet'), rows(DATA / split / 'choose.parquet')
        material_sets[split], group_sets[split] = set(), set()
        pair_ids = set()
        for parent_j, parent_c in zip(source_j, source_c, strict=True):
            if parent_j['task_family'] not in FAMILIES:
                continue
            pair = parent_j['pair_id']
            check(pair not in pair_ids and parent_j['split'] == split and parent_c['split'] == split, 'duplicate or split mismatch')
            pair_ids.add(pair)
            judges = [next(derived_j), next(derived_j)]
            choices = [next(derived_c), next(derived_c)]
            evaluate_pair(parent_j, parent_c, judges, choices)
            family = parent_j['task_family']
            totals[(split, family, 'material_groups')] += 1
            totals[(split, family, 'judge_rows')] += len(judges)
            totals[(split, family, 'choose_rows')] += len(choices)
            totals[(split, family, 'possible_factorial_combinations')] += len(judges) * len(choices)
            material_sets[split].add(parent_j['material_sha256'])
            group_sets[split].update(parent_j['group_keys'])
            if len(pair_ids) % 10000 == 0:
                print('CONTROL_AUDIT_PROGRESS', split, len(pair_ids), flush=True)
        check(next(derived_j, None) is None and next(derived_c, None) is None, 'unused derived rows')
        for op in ('judge', 'choose'):
            check(manifest['files'][f'{split}/{op}.parquet']['rows'] == 2 * len(pair_ids), 'derived count mismatch')
        print('CONTROL_AUDIT_SPLIT_COMPLETE', split, len(pair_ids), flush=True)
    group_overlap = len(group_sets['candidate_train'] & group_sets['candidate_validation'])
    material_overlap = len(material_sets['candidate_train'] & material_sets['candidate_validation'])
    check(group_overlap == 0 and material_overlap == 0, 'known cross-split overlap')
    report = {'status': 'complete_rule_checked_automatic_labels_unreviewed',
              'control_manifest_sha256': sha(manifest_path), 'audit_script_sha256': sha(Path(__file__)),
              'source_manifest_sha256': sha(SOURCE / 'manifest.json'),
              'counts': [{'keys': list(k), 'count': v} for k, v in sorted(totals.items())],
              'known_cross_split_group_overlap': group_overlap, 'exact_material_hash_overlap': material_overlap,
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Independent second pass shares the existing restricted code interpreter.',
                              'Checks use source references and programmatically constructed labels, without human review.',
                              'Exact hashes do not detect paraphrases, translations or pretraining contamination.',
                              'Counterbalanced rows are dependent views of the same source materials.',
                              'No final-test answers were read.']}
    partial.mkdir(parents=True)
    (partial / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    os.replace(partial, DESTINATION)
    print('CONTROL_AUDIT_COMPLETE', json.dumps({'group_overlap': group_overlap, 'material_overlap': material_overlap}), flush=True)


if __name__ == '__main__':
    main()
