#!/usr/bin/env python3
"""Score code content after removing one complete Markdown fence, separately from format.

The existing restricted AST evaluator is reused; generated Python is never
executed directly. Prose plus code or multiple fences are not extracted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
SAFE = ROOT / 'scripts/safe_code_verifier_v0_10.py'
EXTENDED = ROOT / 'experiments/06_functional_skill_composition/safe_code_verifier_v0_11.py'
FENCE = re.compile(r'^\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*$', re.I | re.S)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.mode not in cfg['conditions']:
        raise ValueError('unknown condition')
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    source = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('source data changed')
    gen = run / ('generation' if args.view == 'original' else 'generation_reworded_v0_1') / args.mode
    path = gen / 'predictions.jsonl'
    generation = json.loads((gen / 'result.json').read_text(encoding='utf8'))
    if (generation.get('status') != 'complete' or generation.get('mode') != args.mode
            or generation.get('data_sha256') != sha(source) or generation.get('config_sha256') != sha(CONFIG)
            or generation.get('prediction_sha256') != sha(path)):
        raise ValueError('prediction provenance mismatch')
    spec = importlib.util.spec_from_file_location('candidate_code_eval', EVALUATOR)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    ext_spec = importlib.util.spec_from_file_location('extended_code_interpreter', EXTENDED)
    extended = importlib.util.module_from_spec(ext_spec)
    ext_spec.loader.exec_module(extended)
    if args.view == 'reworded' and (generation.get('view') != 'reworded_v0_1' or generation.get('rewording_sha256') != sha(ROOT / 'configs/data/functional_skill_rewording_v0_1.json')):
        raise ValueError('reworded generation provenance mismatch')
    predictions = {}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            item = json.loads(line)
            if item['sample_id'] in predictions or not isinstance(item['response'], str):
                raise ValueError('duplicate or malformed prediction')
            predictions[item['sample_id']] = item['response']
    if len(predictions) != 2600:
        raise ValueError('unexpected prediction count')
    selected = []
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['task_family'] == 'synthetic_python_repair' and row['operation'] in ('produce', 'change'):
                selected.append(row)
    if len(selected) != 200 or Counter(row['operation'] for row in selected) != {'produce': 100, 'change': 100}:
        raise ValueError('unexpected code subset')
    dest = run / 'supplemental_reworded_v0_1' / args.view / 'code_extended_diagnostic' / args.mode
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    buckets = defaultdict(Counter)
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in selected:
            response = predictions[row['sample_id']]
            fence = FENCE.fullmatch(response)
            code = fence.group(1) if fence else response
            verifier = json.loads(row['verifier_json'])
            strict, _ = evaluator.code_metrics(response, verifier)
            normalized, details = evaluator.code_metrics(code, verifier)
            extended_results = {}
            for kind, test_key in (('public', 'public_tests'), ('heldout', 'heldout_tests')):
                try:
                    extended_results[kind] = bool(extended.verify(code, verifier[test_key])['all_passed'])
                except (ValueError, KeyError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
                    extended_results[kind] = None
                old_value = normalized[kind + '_test_all_passed']
                if old_value is not None and extended_results[kind] != old_value:
                    raise ValueError('extended and original interpreters disagree on supported code')
            metrics = {'extended_public_tests_passed': extended_results['public'],
                       'extended_heldout_tests_passed': extended_results['heldout'],
                       'strict_format_valid': strict['format_valid'], 'single_markdown_fence_only': bool(fence),
                       'normalized_function_format_valid': normalized['format_valid'],
                       'normalized_public_tests_passed': normalized['public_test_all_passed'],
                       'normalized_heldout_tests_passed': normalized['heldout_test_all_passed']}
            item = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'task_family', 'operation',
                    'source_dataset', 'language', 'group_keys', 'material_sha256')}
            item.update({'metrics': metrics, 'details': {'code_extraction': 'single_full_fence' if fence else 'unchanged',
                         'normalized_verifier': details, 'candidate_reference_status': 'unreviewed'}})
            out.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
            for key in ((row['split'], row['task_family'], row['operation']),
                        (row['split'], row['task_family'], row['operation'], row['source_dataset'], row['language'])):
                for metric, value in metrics.items():
                    bucket = buckets[(*key, metric)]
                    bucket['applicable'] += 1
                    if value is None:
                        bucket['unavailable'] += 1
                    else:
                        bucket['measured'] += 1
                        bucket['matched' if value else 'not_matched'] += 1
    # Include the reused evaluator and verifier digests because they define the scoring contract.
    report = {'status': 'candidate_contract_evaluation_not_human_reviewed', 'samples': len(selected),
              'references_sha256': sha(source), 'predictions_sha256': sha(path),
              'evaluator_sha256': sha(Path(__file__)), 'code_evaluator_sha256': sha(EVALUATOR),
              'restricted_verifier_sha256': sha(SAFE), 'extended_verifier_sha256': sha(EXTENDED), 'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'summary': [{'keys': list(k), **dict(v)} for k, v in sorted(buckets.items())],
              'limitations': ['Post-hoc diagnostic added after inspecting Base code formatting and unsupported AST patterns.',
                  'Only a whole response containing one Markdown fence is unwrapped; surrounding prose is not stripped.',
                  'The required strict format remains separate; passing after fence removal does not mean format was satisfied.',
                  'Both AST interpreters support limited Python subsets; unsupported code is unavailable, not failed.',
                  'Public and candidate held-out tests are finite and do not prove program correctness.',
                  'References and natural language instructions have not been independently human reviewed.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('CODE_EXTENDED_DIAGNOSTIC_COMPLETE', args.mode, len(selected), flush=True)


if __name__ == '__main__':
    main()
