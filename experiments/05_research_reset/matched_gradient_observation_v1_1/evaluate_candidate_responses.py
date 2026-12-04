#!/usr/bin/env python3
"""Score candidate matched-data responses with narrow, explicit contracts.

The source references and automatic span labels are candidates, not an
independent human gold standard. No arbitrary generated code is executed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import safe_code_verifier_v0_10 as safe_code

OPS = ('produce', 'judge', 'choose', 'change')
FAMILIES = ('reading_qa_exact_control', 'source_multiple_choice', 'synthetic_constraint_table',
            'synthetic_python_repair', 'chinese_counterfactual_edit')
TABLE_LINE = re.compile(r'^([^|\r\n]+?)\s*\|\s*conclusion:\s*(.*?)\s*\|\s*evidence:\s*(.*?)\s*\|\s*reason:\s*(.*?)\s*$')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f'blank line in {path}:{number}')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'not an object in {path}:{number}')
            yield row


def object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field')
        result[key] = value
    return result


def parse_object(text):
    try:
        result = json.loads(text, object_pairs_hook=object_without_duplicates,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError('non-finite JSON')))
    except (TypeError, ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def score_json(row, response, fields):
    target = parse_object(row['target'])
    if target is None or any(not isinstance(target.get(key), str) for key in fields):
        raise ValueError('invalid candidate target JSON for ' + row['sample_id'])
    actual = parse_object(response)
    valid = actual is not None and all(isinstance(actual.get(key), str) for key in fields)
    metrics = {'format_valid': valid}
    for key, metric in fields.items():
        present = actual is not None and isinstance(actual.get(key), str)
        metrics[metric] = (actual[key] == target[key]) if present else None
    return metrics, actual, target


def code_metrics(response, verifier):
    metrics = {'format_valid': False, 'public_test_all_passed': None, 'heldout_test_all_passed': None}
    details = {'public_verifier_status': 'not_run', 'heldout_verifier_status': 'not_run'}
    if len(response) > 10000:
        details['format_reason'] = 'response_too_long_for_restricted_verifier'
        return metrics, details
    try:
        tree = ast.parse(response)
        valid = (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                 and tree.body[0].name == 'solve')
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        valid = False
    metrics['format_valid'] = valid
    if not valid:
        return metrics, details
    for prefix, key in (('public', 'public_tests'), ('heldout', 'heldout_tests')):
        tests = verifier.get(key)
        if not isinstance(tests, list) or not tests:
            raise ValueError('invalid candidate test cases')
        try:
            result = safe_code.verify(response, tests)
        except (ValueError, KeyError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
            details[prefix + '_verifier_status'] = 'unsupported_or_verifier_error'
            continue
        metrics[prefix + '_test_all_passed'] = bool(result['all_passed'])
        details[prefix + '_verifier_status'] = 'measured_restricted_ast'
        details[prefix + '_tests_passed'] = result['passed']
        details[prefix + '_tests_total'] = result['total']
    return metrics, details


def table_judge_metrics(response, verifier):
    claims = verifier.get('claims')
    if not isinstance(claims, list) or not claims:
        raise ValueError('invalid table claims')
    expected_ids = [claim['id'] for claim in claims]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError('duplicate reference table claim')
    parsed = {}
    malformed = False
    for line in response.splitlines():
        match = TABLE_LINE.fullmatch(line)
        if not match:
            malformed = True
            continue
        claim_id, conclusion, evidence, reason = match.groups()
        if claim_id in parsed:
            malformed = True
            continue
        parsed[claim_id] = {'conclusion': conclusion, 'evidence': evidence, 'reason': reason}
    format_valid = not malformed and set(parsed) == set(expected_ids)
    per_claim = []
    for claim in claims:
        item = parsed.get(claim['id'])
        observed = 'null' if claim['observed'] is None else str(claim['observed'])
        expected_evidence = claim['candidate'] + '.' + claim['field'] + '=' + observed
        per_claim.append({
            'claim_id': claim['id'],
            'conclusion_reference_match': item['conclusion'] == claim['conclusion'] if item else None,
            'evidence_reference_match': item['evidence'] == expected_evidence if item else None,
            'reason_nonempty': bool(item['reason'].strip()) if item else None,
            'reason_semantic_status': 'not_evaluated',
        })
    def all_available(name):
        values = [item[name] for item in per_claim]
        return all(values) if all(value is not None for value in values) else None
    metrics = {'format_valid': format_valid,
               'all_conclusions_reference_match': all_available('conclusion_reference_match'),
               'all_evidence_reference_match': all_available('evidence_reference_match'),
               'all_reasons_nonempty': all_available('reason_nonempty')}
    return metrics, {'claims': per_claim, 'reason_semantic_status': 'not_evaluated'}


def evaluate(row, response):
    family, operation = row['task_family'], row['operation']
    if family not in FAMILIES or operation not in OPS or not isinstance(response, str):
        raise ValueError('unsupported family, operation or response')
    try:
        verifier = json.loads(row['verifier_json'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('invalid candidate verifier') from exc
    details = {'source_reference_status': 'candidate_unreviewed',
               'natural_language_reason_semantics': 'not_evaluated'}
    metrics = {}
    if family == 'synthetic_constraint_table' and operation == 'judge':
        metrics, extra = table_judge_metrics(response, verifier)
        details.update(extra)
    elif family == 'synthetic_python_repair' and operation in ('produce', 'change'):
        metrics, extra = code_metrics(response, verifier)
        details.update(extra)
    elif family == 'reading_qa_exact_control' and operation == 'judge':
        metrics, _, _ = score_json(row, response, {'verdict': 'conclusion_reference_match',
                                                   'evidence': 'evidence_reference_match'})
    elif family == 'reading_qa_exact_control' and operation == 'choose':
        metrics, _, _ = score_json(row, response, {'choice': 'decision_reference_match',
                                                   'answer': 'evidence_reference_match'})
    elif family == 'source_multiple_choice' and operation == 'judge':
        metrics, _, _ = score_json(row, response, {'verdict': 'conclusion_reference_match',
                                                   'answer_id': 'answer_id_reference_match'})
        details['evidence_status'] = 'not_annotated_by_source_contract'
    elif family == 'source_multiple_choice' and operation in ('choose', 'change'):
        metrics, _, _ = score_json(row, response, {'choice': 'decision_reference_match',
                                                   'answer': 'answer_text_reference_match'})
        details['evidence_status'] = 'not_annotated_by_source_contract'
    elif family == 'synthetic_constraint_table' and operation == 'choose':
        metrics, _, _ = score_json(row, response, {'decision': 'decision_reference_match',
                                                   'reason': 'reason_code_reference_match',
                                                   'assessments': 'assessments_reference_match'})
        details['reason_code_is_not_natural_language_semantic_quality'] = True
    elif family == 'synthetic_python_repair' and operation == 'judge':
        metrics, actual, target = score_json(row, response, {'verdict': 'conclusion_reference_match',
                                                              'evidence': 'evidence_reference_match'})
        if actual is not None and isinstance(actual.get('evidence'), str):
            a, b = parse_object(actual['evidence']), parse_object(target['evidence'])
            if a is not None and b is not None:
                metrics['evidence_reference_match'] = (json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
    elif family == 'synthetic_python_repair' and operation == 'choose':
        metrics, _, _ = score_json(row, response, {'choice': 'decision_reference_match'})
        details['evidence_status'] = 'not_required_by_contract'
    elif family == 'chinese_counterfactual_edit' and operation == 'judge':
        metrics, _, _ = score_json(row, response, {'verdict': 'conclusion_reference_match',
                                                   'reference': 'evidence_reference_match'})
    elif family == 'chinese_counterfactual_edit' and operation == 'choose':
        metrics, _, _ = score_json(row, response, {'choice': 'decision_reference_match',
                                                   'replacement': 'evidence_reference_match'})
    else:
        # Exact output is a contract metric, not a general semantic correctness score.
        metrics = {'exact_candidate_target_match': response == row['target']}
        details['format_status'] = 'not_separately_measurable_for_free_text'
        if family == 'source_multiple_choice':
            details['evidence_status'] = 'not_annotated_by_source_contract'
    metrics['response_nonempty'] = bool(response.strip())
    if not isinstance(row.get('group_keys'), list) or not isinstance(row.get('material_sha256'), str):
        raise ValueError('missing candidate source groups or material hash')
    return {'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'split': row['split'],
            'task_family': family, 'operation': operation, 'source_dataset': row['source_dataset'],
            'language': row['language'], 'group_keys': row['group_keys'],
            'material_sha256': row['material_sha256'], 'metrics': metrics, 'details': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True, help='candidate JSONL or JSONL.GZ with targets and verifier')
    parser.add_argument('--predictions', type=Path, required=True, help='JSONL with sample_id and response')
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    references = {}
    for row in read_jsonl(args.references):
        sample = row.get('sample_id')
        if not isinstance(sample, str) or sample in references:
            raise ValueError('missing or duplicate reference sample id')
        references[sample] = row
    predictions = {}
    for row in read_jsonl(args.predictions):
        sample = row.get('sample_id')
        if not isinstance(sample, str) or sample in predictions or not isinstance(row.get('response'), str):
            raise ValueError('missing, duplicate or invalid prediction')
        predictions[sample] = row['response']
    if not references or set(references) != set(predictions):
        raise ValueError('prediction and reference IDs do not match exactly')
    if {row.get('split') for row in references.values()} - {'candidate_train', 'candidate_validation'}:
        raise ValueError('this development evaluator does not consume final-test references')
    out = args.output_directory.resolve()
    partial = out.with_name(out.name + '.partial')
    if out.exists() or partial.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True)
    buckets = defaultdict(Counter)
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for sample, row in references.items():
            result = evaluate(row, predictions[sample])
            stream.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            strata = ((row['split'], row['task_family'], row['operation']),
                      (row['split'], row['task_family'], row['operation'], row['source_dataset'], row['language']))
            for stratum in strata:
                for name, value in result['metrics'].items():
                    counter = buckets[(*stratum, name)]
                    counter['applicable'] += 1
                    if value is None:
                        counter['unavailable'] += 1
                    elif isinstance(value, bool):
                        counter['measured'] += 1
                        counter['matched' if value else 'not_matched'] += 1
                    else:
                        raise ValueError('unexpected non-boolean metric')
                for claim in result['details'].get('claims', []):
                    for name in ('conclusion_reference_match', 'evidence_reference_match', 'reason_nonempty'):
                        value = claim[name]
                        counter = buckets[(*stratum, 'claim/' + name)]
                        counter['applicable'] += 1
                        if value is None:
                            counter['unavailable'] += 1
                        else:
                            counter['measured'] += 1
                            counter['matched' if value else 'not_matched'] += 1
    summary = {'status': 'candidate_contract_evaluation_not_human_reviewed', 'samples': len(references),
               'references_sha256': digest(args.references), 'predictions_sha256': digest(args.predictions),
               'evaluator_sha256': digest(Path(__file__)), 'per_sample_sha256': digest(partial / 'per_sample.jsonl'),
               'summary': [{'keys': list(key), **dict(value)} for key, value in sorted(buckets.items())],
               'limitations': ['Reference and automatic labels are unreviewed candidates.',
                               'Matching a reference or format is not a universal semantic correctness judgment.',
                               'Natural-language reason quality is not evaluated.',
                               'Restricted Python AST supports only a narrow subset; unsupported code is unscored.',
                               'Public and held-out code cases are finite tests, not proof for all inputs.',
                               'Final-test references are not accepted by this development evaluator.']}
    (partial / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, out)
    print(json.dumps({'status': summary['status'], 'samples': summary['samples'], 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
