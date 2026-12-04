#!/usr/bin/env python3
"""Separate strict format and conservative content checks on completed dev outputs.

Runs only the project's restricted AST interpreters. The extra code cases use
the same program-generated candidate references, so they do not constitute
an independent oracle or new task family.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import ast
import gzip
import importlib.util
import json
import os
import random
import re
import sys

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
sys.path.insert(0, str(ROOT / 'scripts'))
import safe_code_verifier_v0_10 as safe

CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
EXTENDED = ROOT / 'experiments/06_functional_skill_composition/safe_code_verifier_v0_11.py'
FENCE = re.compile(r'^\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*$', re.I | re.S)
OPTION = re.compile(r'^([A-Z]):[ \t]*(.*)$', re.M)
METHODS = ('base', 'skill', 'ordinary', 'cluster_weighted', 'stratified_shuffle', 'cluster_weighted_skill')


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def clean_text(s):
    return ' '.join(s.split()).casefold()


def option_match(row, response):
    # A complete literal reference match is already an unambiguous match even
    # when a candidate spans multiple lines that the simple parser cannot read.
    if response == row['target']:
        return True, 'exact_candidate_reference'
    verifier = json.loads(row['verifier_json'])
    options = dict(OPTION.findall(row['prompt']))
    if len(options) < 2 or verifier['source_answer_id'] not in options:
        return None, 'unsupported_candidate_layout'
    normalized = clean_text(response)
    hits = [key for key, value in options.items() if normalized == clean_text(value)]
    if len(hits) == 1:
        return hits[0] == verifier['source_answer_id'], 'exact_option_text_after_whitespace_normalization'
    match = re.fullmatch(r'\s*([A-Z])(?:\s*[:：.)、]\s*(.*?))?\s*', response, re.S)
    if match and match.group(1) in options:
        ident, content = match.group(1), match.group(2)
        if content and clean_text(content) != clean_text(options[ident]):
            return None, 'option_label_and_text_disagree'
        return ident == verifier['source_answer_id'], 'explicit_option_label'
    return None, 'no_unambiguous_whole_answer'


def table_normalize(text):
    return '\n'.join(line.rstrip() for line in text.strip().splitlines())


def extra_code_cases(row):
    verifier = json.loads(row['verifier_json'])
    reference = verifier['reference_code_is_one_valid_target']
    tree = ast.parse(reference)
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or len(tree.body[0].body) != 1 or not isinstance(tree.body[0].body[0], ast.Return)):
        raise ValueError('candidate reference outside expression contract')
    fn = tree.body[0]
    names = [arg.arg for arg in fn.args.args]
    old = verifier['public_tests'] + verifier['heldout_tests']
    rng = random.Random(int(sha256((row['sample_id'] + ':extra-v1').encode()).hexdigest()[:16], 16))
    first = old[0]['args']
    if len(names) == 1 and isinstance(first[0], str):
        pool = ['', ' ', '\tHello\n', ' aBc ', '无 空 格', '  CAFÉ  ', ' Iİ  ', '\nZ\t', '  123-ABC  ']
        pool += [' ' * rng.randrange(4) + ''.join(rng.choice('aBCé中123-') for _ in range(rng.randrange(1, 20)))
                 + '\t' * rng.randrange(3) for _ in range(50)]
        args_list = [[x] for x in pool]
    elif all(type(x) is int for x in first) and len(names) in (1, 2):
        constants = [n.value for n in ast.walk(fn.body[0].value)
                     if isinstance(n, ast.Constant) and type(n.value) is int and abs(n.value) <= 100000]
        pool = [-10000, -1001, -101, -2, -1, 0, 1, 2, 99, 100, 101, 1001, 10000]
        pool += [v + delta for v in constants for delta in (-1, 0, 1)]
        pool += [rng.randint(-10000, 10000) for _ in range(50)]
        args_list = [[v] for v in pool] if len(names) == 1 else [[v, rng.choice(pool)] for v in pool]
    else:
        raise ValueError('unknown reference input type')
    seen = {json.dumps(case['args'], ensure_ascii=False) for case in old}
    cases = []
    for args in args_list:
        key = json.dumps(args, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        expected = safe.expression(fn.body[0].value, dict(zip(names, args, strict=True)))
        cases.append({'args': args, 'expected': expected})
        if len(cases) == 64:
            break
    if len(cases) < 20:
        raise ValueError('too few distinct stress cases')
    return cases


def verify_extended(extended, code, cases):
    try:
        return bool(extended.verify(code, cases)['all_passed'])
    except (ValueError, KeyError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', choices=('produce', 'change'), required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    source = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('data hash mismatch')
    reference = {}
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['operation'] == args.operation and row['split'] == 'candidate_validation':
                reference[row['sample_id']] = row
    view = run / 'incremental_evaluation' / args.operation / args.view
    if not all((view / name / 'summary.json').exists() for name in METHODS):
        raise ValueError('all six conditions must be complete before this snapshot')
    out = run / 'supplemental_content_diagnostics_v0_2' / args.operation / args.view
    partial = out.with_name(out.name + '.partial')
    if out.exists() or partial.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True)
    evaluator = module('candidate_eval', EVALUATOR)
    extended = module('extended_safe_eval', EXTENDED)
    selected_families = ('synthetic_python_repair', 'source_multiple_choice', 'synthetic_constraint_table') \
                        if args.operation == 'produce' else ('synthetic_python_repair',)
    buckets = defaultdict(Counter)
    details = []
    source_hashes = {}
    for name in METHODS:
        folder = view / name
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
        prediction_path = folder / 'predictions.jsonl'
        if summary['status'] != 'complete_exploratory' or sha(prediction_path) != summary['predictions_sha256']:
            raise ValueError('prediction provenance mismatch')
        source_hashes[name] = sha(folder / 'summary.json')
        predictions = [json.loads(x) for x in prediction_path.read_text(encoding='utf8').splitlines()]
        if len(predictions) != 500 or len({x['sample_id'] for x in predictions}) != 500:
            raise ValueError('incomplete prediction set')
        family_counts = Counter()
        for pred in predictions:
            row = reference[pred['sample_id']]
            family = row['task_family']
            if family not in selected_families:
                continue
            family_counts[family] += 1
            response = pred['response']
            detail = {'condition': name, 'sample_id': row['sample_id'], 'family': family}
            if family == 'source_multiple_choice':
                content, reason = option_match(row, response)
                metrics = {'strict_reference_match': response == row['target'],
                           'conservative_option_content_match': content}
                detail['classification_rule'] = reason
            elif family == 'synthetic_constraint_table':
                metrics = {'strict_reference_match': response == row['target'],
                           'line_end_whitespace_normalized_match': table_normalize(response) == table_normalize(row['target'])}
            else:
                verifier = json.loads(row['verifier_json'])
                fence = FENCE.fullmatch(response)
                code = fence.group(1) if fence else response
                strict, _ = evaluator.code_metrics(response, verifier)
                extra_cases = extra_code_cases(row)
                metrics = {'strict_function_format': strict['format_valid'],
                           'strict_original_heldout_pass': strict['heldout_test_all_passed'],
                           'single_fence_removed': bool(fence),
                           'content_original_heldout_pass_extended': verify_extended(extended, code, verifier['heldout_tests']),
                           'content_extra_reference_cases_pass_extended': verify_extended(extended, code, extra_cases)}
                detail['extra_case_count'] = len(extra_cases)
            detail['metrics'] = metrics
            details.append(detail)
            for metric, value in metrics.items():
                counts = buckets[(name, family, metric)]
                counts['total'] += 1
                counts['confirmed' if value is True else 'not_matched' if value is False else 'unavailable'] += 1
        if any(family_counts[f] != 100 for f in selected_families):
            raise ValueError('unexpected family sample counts')
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for item in details:
            stream.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'complete_exploratory', 'operation': args.operation, 'view': args.view,
              'methods': list(METHODS), 'samples_per_family_per_method': 100,
              'results': [{'condition': a, 'family': b, 'metric': c, **dict(counts)}
                          for (a, b, c), counts in sorted(buckets.items())],
              'source_data_sha256': sha(source), 'source_summary_sha256': source_hashes,
              'original_evaluator_sha256': sha(EVALUATOR), 'extended_evaluator_sha256': sha(EXTENDED),
              'script_sha256': sha(Path(__file__)), 'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'limitations': ['Post-hoc diagnostics: original strict metrics are retained separately.',
                  'Version 0.2 first accepts a literal reference match, correcting undercounting on multiline options in v0.1.',
                  'Multiple-choice grading uses source answer keys; ambiguous responses remain unavailable.',
                  'Table normalization removes only surrounding and line-end whitespace; it is not full semantic evaluation.',
                  'Code cases compare against program-generated reference expressions and are not independently authored.',
                  'Extra cases increase input coverage within the same few synthetic code templates.',
                  'Only a single full Markdown fence is removed; unsupported Python remains unavailable.',
                  'No arbitrary model-generated code is directly executed; both interpreters use a restricted AST.',
                  'The development families and labels remain unreviewed candidates, and no final test is read.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, out)
    print('CONTENT_DIAGNOSTICS_COMPLETE', args.operation, args.view, len(details), flush=True)


if __name__ == '__main__':
    main()
