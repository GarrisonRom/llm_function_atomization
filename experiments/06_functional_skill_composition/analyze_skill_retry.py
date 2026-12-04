#!/usr/bin/env python3
"""Audit first versus final Skill outputs with the frozen candidate evaluator.

The retry decision itself was made from public input only. This post-hoc audit
may use held-out candidate references, but never supplies them to the model.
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

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
EVALUATOR = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
GENERATOR = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def label(value):
    if value is True:
        return 'confirmed_match'
    if value is False:
        return 'measured_nonmatch'
    if value is None:
        return 'unavailable'
    raise ValueError('unexpected candidate metric value')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('skill', 'sft_skill'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    data = ROOT / cfg['data_directory']
    source = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development data digest mismatch')
    gen = run / 'generation' / args.mode
    result = json.loads((gen / 'result.json').read_text(encoding='utf8'))
    pred = gen / 'predictions.jsonl'
    if (result.get('status') != 'complete' or result.get('mode') != args.mode
            or result.get('data_sha256') != sha(source) or result.get('config_sha256') != sha(CONFIG)
            or result.get('reused_generator_sha256') != sha(GENERATOR)
            or result.get('prediction_sha256') != sha(pred)):
        raise ValueError('generation provenance mismatch')
    rows = {}
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in rows or row['split'] != 'candidate_validation':
                raise ValueError('duplicate or non-development source')
            rows[row['sample_id']] = row
    predictions = {}
    with pred.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in predictions:
                raise ValueError('duplicate prediction')
            predictions[row['sample_id']] = row
    if len(rows) != 2600 or set(rows) != set(predictions):
        raise ValueError('reference and prediction sample IDs differ')
    evaluator = load(EVALUATOR, 'retry_candidate_evaluator')
    generator = load(GENERATOR, 'retry_public_checker')
    status_counts = defaultdict(Counter)
    transitions = defaultdict(Counter)
    costs = defaultdict(Counter)
    details = []
    for sample in sorted(rows):
        row, answer = rows[sample], predictions[sample]
        public = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation', 'task_family',
                                               'instruction_language', 'prompt')}
        first = answer['first_response']
        final = answer['response']
        before, _ = generator.public_check(public, first)
        after, _ = generator.public_check(public, final)
        retry = answer['retry_used']
        calls = answer['calls']
        if (before != answer['public_check_status'] or retry != (before == 'fail')
                or len(calls) != (2 if retry else 1) or (not retry and first != final)):
            raise ValueError('retry record is inconsistent: ' + sample)
        initial_metrics = evaluator.evaluate(row, first)['metrics']
        final_metrics = evaluator.evaluate(row, final)['metrics']
        if set(initial_metrics) != set(final_metrics):
            raise ValueError('first and final metrics differ')
        groupings = ((row['operation'], row['task_family']),
                     (row['operation'], row['task_family'], row['language']))
        for group in groupings:
            status_counts[group]['rows'] += 1
            status_counts[group]['first_' + before] += 1
            status_counts[group]['final_' + after] += 1
            status_counts[group]['retried'] += int(retry)
            status_counts[group]['check_' + before + '_to_' + after] += 1
            for index, call in enumerate(calls):
                prefix = 'first' if index == 0 else 'retry'
                for key in ('input_tokens', 'output_tokens'):
                    costs[group][prefix + '_' + key] += int(call[key])
            if retry:
                for metric in initial_metrics:
                    transition = label(initial_metrics[metric]) + '_to_' + label(final_metrics[metric])
                    transitions[(*group, metric)][transition] += 1
                    transitions[(*group, metric)]['retried_n'] += 1
        details.append({'sample_id': sample, 'operation': row['operation'], 'task_family': row['task_family'],
                        'language': row['language'], 'retried': retry,
                        'first_public_check': before, 'final_public_check': after,
                        'first_metrics': initial_metrics, 'final_metrics': final_metrics})
    dest = run / 'retry_analysis_v0_1' / args.mode
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in details:
            out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'candidate_retry_diagnostic_complete', 'mode': args.mode, 'samples': len(rows),
              'references_sha256': sha(source), 'predictions_sha256': sha(pred), 'config_sha256': sha(CONFIG),
              'evaluator_sha256': sha(EVALUATOR), 'public_checker_sha256': sha(GENERATOR),
              'script_sha256': sha(Path(__file__)), 'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'checks': [{'keys': list(k), **dict(v)} for k, v in sorted(status_counts.items())],
              'retry_metric_transitions': [{'keys': list(k), **dict(v)} for k, v in sorted(transitions.items())],
              'token_costs': [{'keys': list(k), **dict(v)} for k, v in sorted(costs.items())],
              'limitations': ['Post-hoc candidate reference agreement, not independent semantic quality.',
                  'A public check passing does not establish correctness; restricted code checks cover only supported tests.',
                  'Retry transitions describe the selected fail-to-retry cases, not a randomized causal effect of retry.',
                  'Natural-language reason semantics are not assessed; unavailable is kept distinct from nonmatch.',
                  'Only one generation per prompt and one trained adapter seed were used.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('RETRY_DIAGNOSTIC_COMPLETE', args.mode, len(rows), flush=True)


if __name__ == '__main__':
    main()
