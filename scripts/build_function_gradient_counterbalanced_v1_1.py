#!/usr/bin/env python3
"""Build complete train/dev Judge and Choose counterbalance views, without final test."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for dependency in (ROOT / '.deps/pyarrow', ROOT / 'scripts'):
    if dependency.exists():
        sys.path.insert(0, str(dependency))
import pyarrow as pa
import pyarrow.parquet as pq
import build_function_gradient_matched_v1_1 as original
import safe_code_verifier_v0_10 as safe_code

SOURCE = ROOT / 'data/processed/function_gradient_matched/v1.1'
DESTINATION = ROOT / 'data/processed/function_gradient_matched/counterbalanced_controls_v1.1'
EXPECTED_MANIFEST = '9d1b7d60807d88eec72213641a70d5833043e71dc577c4a2fcc713c6a4ff0123'
PROTOCOL = ROOT / 'docs/protocols/function_gradient_counterbalanced_controls_v1_1.md'
FAMILIES = ('reading_qa_exact_control', 'synthetic_python_repair', 'chinese_counterfactual_edit')
SPLITS = ('candidate_train', 'candidate_validation')
SCHEMA = original.SCHEMA.append(pa.field('parent_matched_sample_id', pa.string()))
SCHEMA = SCHEMA.append(pa.field('intervention_factor', pa.string()))
SCHEMA = SCHEMA.append(pa.field('intervention_value', pa.string()))
SCHEMA = SCHEMA.append(pa.field('control_version', pa.string()))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parts(prompt, spans):
    result, cursor = [], 0
    for span in spans:
        start, end = span['start'], span['end']
        require(span['field'] == 'prompt' and isinstance(start, int) and isinstance(end, int)
                and start == cursor and start < end <= len(prompt), 'invalid original input spans')
        result.append((span['role'], prompt[start:end]))
        cursor = end
    require(cursor == len(prompt), 'input spans do not cover prompt')
    return result


def checked_pairs(judge, choose):
    for key in ('pair_id', 'parent_sample_id', 'split', 'task_family', 'material_sha256',
                'group_keys', 'source_dataset', 'language', 'reference_json'):
        require(judge[key] == choose[key], 'pair mismatch: ' + key)
    require(judge['operation'] == 'judge' and choose['operation'] == 'choose', 'operation mismatch')
    left, right = parts(judge['prompt'], judge['input_spans']), parts(choose['prompt'], choose['input_spans'])
    assert_unique = lambda seq, role: sum(x[0] == role for x in seq) == 1
    require(assert_unique(left, 'candidate_response') and assert_unique(right, 'candidates'), 'missing input role')
    require([(a, b) for a, b in left if a not in ('task_instruction', 'candidate_response')]
            == [(a, b) for a, b in right if a not in ('task_instruction', 'candidates')],
            'shared content mismatch')
    return left, right


def options_from(family, verifier):
    if family == 'reading_qa_exact_control':
        pairs = verifier['candidates']
        require(isinstance(pairs, list) and len(pairs) == 2, 'reading options invalid')
        result = dict(pairs)
    else:
        result = verifier['candidates_by_id']
    require(set(result) == {'A', 'B'} and all(isinstance(v, str) and v for v in result.values())
            and result['A'] != result['B'], 'binary options invalid')
    return result


def expected_candidate_text(family, options):
    return ''.join(k + (':\n' if family == 'synthetic_python_repair' else ': ') + options[k] + '\n'
                   for k in ('A', 'B'))


def judge_content(family, proposed):
    prefix = {'reading_qa_exact_control': 'Proposed answer: ',
              'synthetic_python_repair': 'Implementation:\n',
              'chinese_counterfactual_edit': '建议替换值 / Proposed: '}[family]
    return prefix + proposed + '\n'


def judge_response(family, proposed, good, reference, verifier):
    if family == 'reading_qa_exact_control':
        present = proposed == good
        target, spans = original.target_json([('verdict', 'present' if present else 'absent', 'conclusion'),
                                              ('evidence', proposed if present else 'not present in passage', 'evidence')])
        v = {'type': 'literal_substring_check', 'proposed': proposed, 'present': present,
             'first_start_char': verifier['passage'].find(proposed) if present else None}
    elif family == 'chinese_counterfactual_edit':
        matches = proposed == good
        target, spans = original.target_json([('verdict', 'match' if matches else 'mismatch', 'conclusion'),
                                              ('reference', good, 'evidence')])
        v = {'type': 'exact_replacement_value_judgment', 'proposed': proposed, 'replacement': good,
             'expected_verdict': 'match' if matches else 'mismatch', 'counterfactual_edit_not_fact': True}
    else:
        tests = verifier['public_tests']
        checked = safe_code.verify(proposed, tests)
        failed = next((i for i, x in enumerate(checked['results']) if not x['passed']), None)
        if failed is None:
            evidence = f"{checked['passed']}/{checked['total']} supplied cases passed"
        else:
            case = tests[failed]
            evidence = original.compact({'args': case['args'], 'expected': case['expected'],
                                         'actual': checked['results'][failed]['actual']})
        verdict = 'pass' if checked['all_passed'] else 'fail'
        target, spans = original.target_json([('verdict', verdict, 'conclusion'), ('evidence', evidence, 'evidence')])
        v = {'type': 'restricted_ast_code_judgment', 'proposed_code': proposed, 'public_tests': tests,
             'expected_verdict': verdict, 'expected_evidence': evidence,
             'evidence_semantics': 'first failed case or passed/total'}
    return target, spans, v


def choose_response(family, options, good, reference, verifier):
    correct = next(k for k in ('A', 'B') if options[k] == good)
    if family == 'reading_qa_exact_control':
        target, spans = original.target_json([('choice', correct, 'decision'), ('answer', good, 'evidence')])
        v = {'type': 'literal_substring_choice', 'candidates': [[k, options[k]] for k in ('A', 'B')],
             'accepted': good}
    elif family == 'chinese_counterfactual_edit':
        target, spans = original.target_json([('choice', correct, 'decision'), ('replacement', good, 'evidence')])
        v = {'type': 'exact_replacement_value_choice', 'candidates_by_id': options, 'replacement': good,
             'expected_choice': correct, 'counterfactual_edit_not_fact': True}
    else:
        target, spans = original.target_json([('choice', correct, 'decision')])
        v = {'type': 'restricted_ast_code_choice', 'public_tests': verifier['public_tests'],
             'candidates_by_id': options, 'expected_choice': correct}
    return target, spans, v


def changed_row(parent, input_parts, target, output_spans, verifier, value):
    row = deepcopy(parent)
    prompt, input_spans = original.rendered(*input_parts)
    for span in input_spans:
        span['field'] = 'prompt'
    for span in output_spans:
        span['field'] = 'target'
    row['prompt'], row['input_spans'] = prompt, input_spans
    row['target'], row['output_spans'] = target, output_spans
    row['verifier_json'] = original.compact(verifier)
    factor = 'judge_candidate_validity' if row['operation'] == 'judge' else 'choose_correct_position'
    row['parent_matched_sample_id'] = parent['sample_id']
    row['intervention_factor'], row['intervention_value'] = factor, value
    row['control_version'] = 'v1.1'
    row['sample_id'] = parent['sample_id'] + ':counterbalanced:' + value
    row['review_status'] = 'unreviewed'
    row['quality_json'] = original.compact({'source_quality': json.loads(parent['quality_json']),
                                            'derived_status': 'rule_checked_not_human_reviewed'})
    row['derivation_json'] = original.compact({'parent_derivation': json.loads(parent['derivation_json']),
                                               'control': factor, 'value': value})
    require(''.join(row['target'][s['start']:s['end']] for s in output_spans) == target,
            'output span reconstruction mismatch')
    return row


def make_views(judge, choose):
    left, right = checked_pairs(judge, choose)
    family = judge['task_family']
    jv, cv, ref = json.loads(judge['verifier_json']), json.loads(choose['verifier_json']), json.loads(judge['reference_json'])
    opts = options_from(family, cv)
    if family == 'reading_qa_exact_control':
        good = cv['accepted']
        require(ref['answer'] == good, 'reading reference mismatch')
        material = next(text for role, text in left if role == 'material')
        require(material.startswith('Passage:\n') and material.endswith('\n'), 'reading material format')
        passage = material[len('Passage:\n'):-1]
        require(good in passage, 'reading good answer absent')
        env = {'passage': passage}
        proposed = jv['proposed']
    elif family == 'chinese_counterfactual_edit':
        good = cv['replacement']
        require(ref['replacement'] == good and ref['old'] != good, 'edit reference mismatch')
        env = {}
        proposed = jv['proposed']
    else:
        good = ref['corrected_code']
        require(jv['public_tests'] == cv['public_tests'], 'public tests differ')
        env = {'public_tests': jv['public_tests']}
        proposed = jv['proposed_code']
    require(good in opts.values(), 'correct option missing')
    bad = next(v for v in opts.values() if v != good)
    require(proposed in (good, bad), 'judge proposal not in candidate pair')
    if family == 'reading_qa_exact_control':
        require(bad not in env['passage'], 'reading negative occurs in passage')
    elif family == 'synthetic_python_repair':
        require(safe_code.verify(good, env['public_tests'])['all_passed']
                and not safe_code.verify(bad, env['public_tests'])['all_passed'],
                'code public tests do not distinguish options')
    else:
        require(bad == ref['old'], 'edit negative is not original value')
    require(next(text for role, text in left if role == 'candidate_response') == judge_content(family, proposed),
            'original proposed content mismatch')
    require(next(text for role, text in right if role == 'candidates') == expected_candidate_text(family, opts),
            'original candidate content mismatch')
    expected_judge, _, expected_jv = judge_response(family, proposed, good, ref, env)
    expected_choose, _, expected_cv = choose_response(family, opts, good, ref, env)
    require(expected_judge == judge['target'] and expected_choose == choose['target']
            and expected_jv == jv and expected_cv == cv, 'original targets or verifier differ')

    results = {'judge': [], 'choose': []}
    for value, item in (('valid', good), ('invalid', bad)):
        target, spans, verifier = judge_response(family, item, good, ref, env)
        replacement = [('candidate_response', judge_content(family, item)) if role == 'candidate_response' else (role, text)
                       for role, text in left]
        results['judge'].append(changed_row(judge, replacement, target, spans, verifier, value))
    for value in ('A', 'B'):
        order = {'A': good, 'B': bad} if value == 'A' else {'A': bad, 'B': good}
        target, spans, verifier = choose_response(family, order, good, ref, env)
        replacement = [('candidates', expected_candidate_text(family, order)) if role == 'candidates' else (role, text)
                       for role, text in right]
        results['choose'].append(changed_row(choose, replacement, target, spans, verifier, value))
    return results


def expected_counts(manifest, split):
    counts = Counter()
    for item in manifest['rows_by_split_operation_family_language']:
        s, op, family, _language = item['keys']
        if s == split and op == 'judge' and family in FAMILIES:
            counts[family] += item['count']
    return counts


def main():
    started = time.monotonic()
    manifest_path = SOURCE / 'manifest.json'
    require(sha(manifest_path) == EXPECTED_MANIFEST, 'source manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    require(manifest['status'] == 'built_rule_checked_candidate_not_human_reviewed', 'source status mismatch')
    require(manifest['builder_sha256'] == sha(ROOT / 'scripts/build_function_gradient_matched_v1_1.py')
            and manifest['verifier_sha256'] == sha(ROOT / 'scripts/safe_code_verifier_v0_10.py'),
            'source builder or verifier hash mismatch')
    partial = DESTINATION.with_name(DESTINATION.name + '.partial')
    if DESTINATION.exists() or partial.exists():
        raise FileExistsError(DESTINATION)
    require(PROTOCOL.is_file(), 'missing protocol')
    partial.mkdir(parents=True)
    counts, files = Counter(), {}
    for split in SPLITS:
        inputs = {}
        for op in ('judge', 'choose'):
            rel = f'{split}/{op}.parquet'
            path = SOURCE / rel
            info = manifest['files'][rel]
            require(sha(path) == info['sha256'], 'source file hash mismatch: ' + rel)
            inputs[op] = pq.ParquetFile(path)
            require(inputs[op].metadata.num_rows == info['rows'], 'source row count mismatch: ' + rel)
        require(inputs['judge'].metadata.num_rows == inputs['choose'].metadata.num_rows, 'source operation length mismatch')
        split_out = partial / split
        split_out.mkdir()
        writers = {op: pq.ParquetWriter(split_out / (op + '.parquet'), SCHEMA, compression='zstd')
                   for op in ('judge', 'choose')}
        buffers = {op: [] for op in writers}
        try:
            j_batches = inputs['judge'].iter_batches(batch_size=512)
            c_batches = inputs['choose'].iter_batches(batch_size=512)
            seen_pairs = set()
            for jb, cb in zip(j_batches, c_batches, strict=True):
                left, right = jb.to_pylist(), cb.to_pylist()
                require(len(left) == len(right), 'source batch lengths differ')
                for judge, choose in zip(left, right, strict=True):
                    family = judge['task_family']
                    if family not in FAMILIES:
                        continue
                    require(judge['pair_id'] not in seen_pairs, 'duplicate source pair')
                    seen_pairs.add(judge['pair_id'])
                    views = make_views(judge, choose)
                    counts[(split, family, 'groups')] += 1
                    for op in writers:
                        require(len(views[op]) == 2, 'missing control view')
                        buffers[op].extend(views[op])
                        for row in views[op]:
                            counts[(split, family, op, row['intervention_value'])] += 1
                        if len(buffers[op]) >= 1024:
                            writers[op].write_table(pa.Table.from_pylist(buffers[op], schema=SCHEMA))
                            buffers[op].clear()
                if len(seen_pairs) and len(seen_pairs) % 10000 < len(left):
                    print('CONTROL_BUILD_PROGRESS', split, len(seen_pairs), flush=True)
            for op in writers:
                if buffers[op]:
                    writers[op].write_table(pa.Table.from_pylist(buffers[op], schema=SCHEMA))
            expected = expected_counts(manifest, split)
            require(set(expected) == set(FAMILIES) and all(expected.values()), 'missing source family')
            for family, n in expected.items():
                require(counts[(split, family, 'groups')] == n, 'family group count mismatch: ' + family)
                for op, values in (('judge', ('valid', 'invalid')), ('choose', ('A', 'B'))):
                    for value in values:
                        require(counts[(split, family, op, value)] == n, 'control condition count mismatch')
        finally:
            for writer in writers.values():
                writer.close()
        for op in writers:
            path = split_out / (op + '.parquet')
            info = {'rows': pq.ParquetFile(path).metadata.num_rows, 'bytes': path.stat().st_size, 'sha256': sha(path)}
            require(info['rows'] == 2 * len(seen_pairs), 'derived file row count mismatch')
            files[f'{split}/{op}.parquet'] = info
        print('CONTROL_BUILD_SPLIT_COMPLETE', split, len(seen_pairs), flush=True)
    report = {'status': 'complete_rule_checked_candidates_unreviewed', 'dataset_id': 'function_gradient_counterbalanced_controls',
              'version': 'v1.1', 'source_manifest_sha256': sha(manifest_path),
              'source_builder_sha256': sha(ROOT / 'scripts/build_function_gradient_matched_v1_1.py'),
              'verifier_sha256': sha(ROOT / 'scripts/safe_code_verifier_v0_10.py'),
              'builder_sha256': sha(Path(__file__)), 'protocol_sha256': sha(PROTOCOL),
              'files': files, 'counts': [{'keys': list(k), 'count': v} for k, v in sorted(counts.items())],
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Derived Judge/Choose views share materials; records are not independent.',
                              'No final test was read or modified; no model gradients were computed.',
                              'Source rights and automatic labels remain unreviewed.',
                              'Public code tests are finite and use a restricted interpreter.',
                              'Breaking label coupling does not control all format, wording or content effects.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    os.replace(partial, DESTINATION)
    print('CONTROL_BUILD_COMPLETE', json.dumps(files), flush=True)


if __name__ == '__main__':
    main()
