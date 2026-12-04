#!/usr/bin/env python3
"""Evaluate the three new span-direction SFT arms on the frozen cross-source dev set.

This reuses the exact previously evaluated examples and ordinary-SFT outputs.
The queue waits for training to finish and never overwrites an earlier run.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
MIL = BASE / 'unlabeled_span_mil_v0_1'
TRAIN_CONTROL = BASE / 'unlabeled_span_mil_v0_1_direction_control'
ORIGINAL = BASE / 'supervised_guided_cross_source_v0_1'
ORIGINAL_TRAIN = BASE / 'supervised_guided_sft_v0_1'
ORIGINAL_CONFIG = ROOT / 'configs/training/supervised_guided_cross_source_v0_1.json'
CROSS_SCRIPT = ROOT / 'experiments/10_online_sft_token_gradients/supervised_guided_cross_source_v0_1.py'
OUT = BASE / 'unlabeled_span_mil_v0_1_cross_source'
CONTROL = BASE / 'unlabeled_span_mil_v0_1_cross_source_control'
OPS = ('produce', 'judge', 'choose', 'change')
METHODS = ('supervised', 'unsupervised', 'random')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic(path, data):
    tmp = path.with_name(path.name + '.partial.' + str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def verify_existing(cfg):
    plan = read(ORIGINAL / 'plan.json')
    if (plan['status'] != 'prepared' or plan['config_sha256'] != sha(ORIGINAL_CONFIG)
            or plan['script_sha256'] != sha(CROSS_SCRIPT)
            or plan['sample_file_sha256'] != sha(ORIGINAL / 'development_samples.jsonl')
            or plan['primary_plan_sha256'] != sha(ORIGINAL_TRAIN / 'plan.json')):
        raise ValueError('previous cross-source inputs or evaluator changed')
    if cfg['gpu_max_memory_fraction'] > .4 or cfg['disk_min_remaining_gib'] < 35:
        raise ValueError('resource contract invalid')
    samples = rows(ORIGINAL / 'development_samples.jsonl')
    if Counter(r['operation'] for r in samples) != Counter({op: 32 for op in OPS}):
        raise ValueError('unexpected frozen development sample counts')
    for op in OPS:
        folder = ORIGINAL / 'arms' / op / 'ordinary_sft'
        result = read(folder / 'result.json')
        train = read(ORIGINAL_TRAIN / 'arms' / op / 'ordinary_sft/result.json')
        if (result['status'] != 'complete' or train['status'] != 'complete'
                or result['adapter_sha256'] != train['adapter_sha256']
                or train['adapter_sha256'] != sha(ORIGINAL_TRAIN / 'arms' / op / 'ordinary_sft/adapter/adapter_model.safetensors')):
            raise ValueError('ordinary baseline or its adapter changed: ' + op)
        expected = {r['sample_id'] for r in samples if r['operation'] == op}
        observed = rows(folder / 'per_sample.jsonl')
        if len(observed) != 32 or {r['sample_id'] for r in observed} != expected:
            raise ValueError('ordinary baseline development rows differ: ' + op)
    return plan


def prepare(cfg, baseline_plan):
    OUT.mkdir()
    old_train_sha = sha(ORIGINAL_TRAIN / 'plan.json')
    old_train_plan = read(ORIGINAL_TRAIN / 'plan.json')
    for method in METHODS:
        source = MIL / 'direction_sft' / (method + '_selected')
        train_plan = read(source / 'plan.json')
        if (train_plan['baseline_plan_sha256'] != old_train_sha
                or train_plan['training'] != old_train_plan['training']
                or train_plan['validation'] != old_train_plan['validation']
                or train_plan['starting_adapter_sha256'] != old_train_plan['starting_adapter_sha256']):
            raise ValueError('training plan differs from ordinary baseline: ' + method)
        dest = OUT / method
        dest.mkdir()
        new_cfg = dict(cfg)
        new_cfg.update({'experiment_id': 'unlabeled_mil_cross_source_' + method + '_v0_1',
                        'primary_directory': str(source.relative_to(ROOT)),
                        'output_directory': str(dest.relative_to(ROOT)),
                        'arms': ['selected_direction']})
        config_path = dest / 'eval_config.json'
        atomic(config_path, new_cfg)
        shutil.copyfile(ORIGINAL / 'development_samples.jsonl', dest / 'development_samples.jsonl')
        if sha(dest / 'development_samples.jsonl') != baseline_plan['sample_file_sha256']:
            raise ValueError('development sample copy changed')
        plan = dict(baseline_plan)
        plan.update({'config_sha256': sha(config_path), 'script_sha256': sha(CROSS_SCRIPT),
                     'primary_plan_sha256': sha(source / 'plan.json'),
                     'ordinary_cross_source_plan_sha256': sha(ORIGINAL / 'plan.json'),
                     'queue_script_sha256': sha(Path(__file__))})
        atomic(dest / 'plan.json', plan)


def relaxed(row):
    label = row['parsed_label']
    if label is not None or row['operation'] != 'choose' or row['generated'] is None:
        return label
    match = re.match(r'^@([AB])(?:[\s:.)\-]|$)', row['generated'].strip(), flags=re.I)
    return match.group(1).upper() if match else None


def label_summary(items, relaxed_mode=False):
    generated = [r for r in items if r['generated'] is not None]
    labels = [relaxed(r) if relaxed_mode else r['parsed_label'] for r in generated]
    return {'n': len(generated), 'matches_source': sum(p == r['reference'] for p, r in zip(labels, generated)),
            'unparsed': sum(p is None for p in labels),
            'predictions': dict(Counter(p if p is not None else '<unparsed>' for p in labels))}


def paired_nll(current, baseline, seed):
    differences = [current[k]['reference_nll'] - baseline[k]['reference_nll'] for k in sorted(baseline)]
    if not all(math.isfinite(x) for x in differences):
        raise ValueError('nonfinite evaluation NLL')
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(5000))
    return {'n': len(differences), 'mean_difference_from_ordinary': sum(differences) / len(differences),
            'answer_bootstrap_95_percent_interval': [means[125], means[4874]],
            'lower_nll_count': sum(x < -1e-8 for x in differences),
            'higher_nll_count': sum(x > 1e-8 for x in differences)}


def summarize():
    comparison, blind, key = {}, [], []
    samples = rows(ORIGINAL / 'development_samples.jsonl')
    for op in OPS:
        baseline = rows(ORIGINAL / 'arms' / op / 'ordinary_sft/per_sample.jsonl')
        allrows = {'ordinary_sft': baseline}
        for method in METHODS:
            folder = OUT / method / 'arms' / op / 'selected_direction'
            result = read(folder / 'result.json')
            if result['status'] != 'complete':
                raise ValueError('incomplete cross-source arm: ' + op + '/' + method)
            allrows[method] = rows(folder / 'per_sample.jsonl')
        indexed = {method: {r['sample_id']: r for r in items} for method, items in allrows.items()}
        expected = set(indexed['ordinary_sft'])
        for method in indexed:
            if len(allrows[method]) != 32 or set(indexed[method]) != expected:
                raise ValueError('evaluation samples not exactly paired: ' + op + '/' + method)
            for sid in expected:
                if indexed[method][sid]['reference'] != indexed['ordinary_sft'][sid]['reference']:
                    raise ValueError('reference mismatch: ' + sid)
        comparison[op] = {}
        for method, items in allrows.items():
            item = {'n': len(items), 'mean_reference_nll': sum(r['reference_nll'] for r in items) / len(items)}
            if method != 'ordinary_sft':
                item['paired_nll'] = paired_nll(indexed[method], indexed['ordinary_sft'], 20261120)
            if op in ('judge', 'choose'):
                item['strict_label'] = label_summary(items)
                if op == 'choose':
                    item['relaxed_at_sign_label'] = label_summary(items, True)
            comparison[op][method] = item
        # Four cases per operation. All models see exactly the same case; method
        # names are kept only in the separate answer key.
        candidates = [r for r in samples if r['operation'] == op and all(
            indexed[m][r['sample_id']]['generated'] is not None for m in indexed)]
        if len(candidates) < 4:
            raise ValueError('not enough generated outputs for paired blind review: ' + op)
        for case_index, sample in enumerate(candidates[:4], 1):
            sid = sample['sample_id']
            order = list(indexed)
            random.Random('blind-review-v1|' + sid).shuffle(order)
            review_id = op + '-' + str(case_index).zfill(2)
            blind.append({'review_id': review_id, 'operation': op, 'prompt': sample['prompt'],
                          'upstream_reference_unverified': sample['reference'],
                          'candidates': [{'candidate': 'output_' + str(i + 1),
                                          'response': indexed[m][sid]['generated'],
                                          'review': {'format': None, 'conclusion': None, 'evidence': None,
                                                     'reasoning': None, 'notes': None}}
                                         for i, m in enumerate(order)]})
            key.append({'review_id': review_id, 'sample_id': sid,
                        'candidate_methods': {'output_' + str(i + 1): m for i, m in enumerate(order)}})
    for name, data in [('blind_review.jsonl', blind), ('blind_review_key.jsonl', key)]:
        with (OUT / name).open('x', encoding='utf8', newline='\n') as stream:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    atomic(OUT / 'summary.json', {'status': 'complete_exploratory', 'results': comparison,
           'blind_review_cases': len(blind),
           'limitations': ['Existing development set, not a model-unseen final test.',
              'Changes of source, task and prompt are entangled.',
              'Upstream labels/references and evidence have not been independently verified.',
              'NLL is reference likelihood, not task correctness; strict labels do not score reasons or evidence.',
              'One training seed, one direction budget, one angle and one random-control draw.',
              'Bootstrap resamples evaluation answers only; it does not represent training-seed uncertainty.',
              'Blind-review material is unreviewed and small; the separate key is not a rating.'],
           'completed_utc': datetime.now(timezone.utc).isoformat()})


def main():
    if CONTROL.exists() or OUT.exists():
        raise FileExistsError('refusing to overwrite cross-source output or control')
    cfg = read(ORIGINAL_CONFIG)
    baseline_plan = verify_existing(cfg)
    CONTROL.mkdir()
    status = CONTROL / 'queue_status.json'
    start = time.monotonic()
    done = []
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OPENBLAS_NUM_THREADS': '2',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'}
    boot = ("import importlib.util,json,sys\nfrom pathlib import Path\n"
            "spec=importlib.util.spec_from_file_location('cross_eval',sys.argv[1])\n"
            "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "m.CONFIG=Path(sys.argv[2]); cfg=json.loads(m.CONFIG.read_text(encoding='utf8'))\n"
            "m.arm(cfg,sys.argv[3],'selected_direction')\n")
    try:
        while True:
            train = read(TRAIN_CONTROL / 'queue_status.json')
            if train['status'] == 'complete':
                break
            if train['status'] != 'running':
                raise RuntimeError('direction SFT did not complete: ' + str(train))
            atomic(status, {'status': 'waiting_for_direction_sft', 'training_current': train.get('current'),
                            'training_completed': len(train.get('completed', [])),
                            'elapsed_seconds': round(time.monotonic() - start, 1)})
            time.sleep(10)
        prepare(cfg, baseline_plan)
        for op in OPS:
            for method in METHODS:
                name = op + '__' + method
                config_path = OUT / method / 'eval_config.json'
                with (CONTROL / (name + '.log')).open('xb', buffering=0) as stream:
                    child = subprocess.Popen([sys.executable, '-u', '-c', boot, str(CROSS_SCRIPT),
                                              str(config_path), op], cwd=ROOT, env=env,
                                             stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                    atomic(status, {'status': 'running', 'current': name, 'child_pid': child.pid,
                                    'completed': done, 'total_jobs': 12,
                                    'elapsed_seconds': round(time.monotonic() - start, 1)})
                    print('MIL_CROSS_START', name, child.pid, flush=True)
                    code = child.wait()
                if code:
                    raise RuntimeError('cross-source arm failed: ' + name + '; exit=' + str(code))
                done.append(name)
                print('MIL_CROSS_DONE', name, flush=True)
        summarize()
        atomic(status, {'status': 'complete', 'completed': done, 'total_jobs': 12,
                        'elapsed_seconds': round(time.monotonic() - start, 1)})
        print('MIL_CROSS_COMPLETE', flush=True)
    except BaseException as exc:
        atomic(status, {'status': 'failed_or_interrupted', 'completed': done, 'error': str(exc),
                        'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - start, 1)})
        raise


if __name__ == '__main__':
    main()
