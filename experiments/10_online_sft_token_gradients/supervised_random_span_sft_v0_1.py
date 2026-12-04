#!/usr/bin/env python3
"""Add an answer/count/length-matched random-span control to guided SFT.

All token gradients are from the existing teacher-forced SFT capture. This
control changes span selection only; it reuses the original arm implementation
and original training/validation plan. No language-model output is generated
to construct the directions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import gzip
import importlib.util
import json
import math
import random
import shutil
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/supervised_random_span_sft_v0_1.json'
CROSS_CONFIG = ROOT/'configs/training/supervised_random_span_cross_source_v0_1.json'
CORE_PATH = ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py'
CROSS_PATH = ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_cross_source_v0_1.py'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


core = load_module('guided_random_span_core', CORE_PATH)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sample_intervals(lengths, length, rng):
    """Shuffle matched lengths, then sample nonnegative gaps with <=2 overlap."""
    lengths = list(lengths)
    rng.shuffle(lengths)
    count = len(lengths)
    if not count:
        raise ValueError('each selected answer requires at least one window')
    slack = length - sum(lengths) + 2*(count-1)
    if slack < 0:
        raise ValueError('matched lengths cannot fit with required overlap')
    # Uniformly sample a weak composition of slack into count+1 gaps.
    bars = sorted(rng.sample(range(slack+count), count))
    gaps = [bars[0]] + [bars[i]-bars[i-1]-1 for i in range(1, count)] + [slack+count-1-bars[-1]]
    if len(gaps) != count+1 or sum(gaps) != slack or any(g < 0 for g in gaps):
        raise ValueError('random gap construction failed')
    intervals = []
    start = gaps[0]
    for i, span_len in enumerate(lengths):
        end = start + span_len
        intervals.append((start, end))
        if i < count-1:
            start = end - 2 + gaps[i+1]
    if intervals[-1][1]+gaps[-1] != length:
        raise ValueError('random gaps do not end at target length')
    return intervals


def prepare(cfg):
    output = ROOT/cfg['output_directory']
    original = ROOT/cfg['original_experiment_directory']
    capture = ROOT/cfg['capture_directory']
    analysis = ROOT/cfg['analysis_directory']
    if output.exists():
        raise FileExistsError('refusing to overwrite ' + str(output))
    if shutil.disk_usage(output.parent).free < cfg['disk_min_remaining_gib']*1024**3:
        raise RuntimeError('disk reserve unavailable')
    old_cfg_path = ROOT/'configs/training/supervised_guided_sft_v0_1.json'
    old_cfg = read(old_cfg_path)
    same = ['model', 'capture_directory', 'analysis_directory', 'starting_adapter', 'dataset_directory',
            'operations', 'minimum_span_tokens', 'maximum_span_tokens', 'maximum_selected_overlap_tokens',
            'train_answers_per_operation', 'validation_answers_per_operation', 'other_operation_eval_answers',
            'generation_answers_per_operation', 'generation_max_new_tokens', 'batch_size', 'epochs',
            'learning_rate', 'weight_decay', 'gradient_clip_norm', 'rotation_angle_radians', 'seed',
            'gpu_max_memory_fraction', 'gpu_min_free_gib', 'disk_min_remaining_gib']
    if any(cfg[key] != old_cfg[key] for key in same):
        raise ValueError('a controlled SFT setting differs from the original experiment')
    old_plan = read(original/'plan.json')
    if old_plan['status'] != 'prepared' or old_plan['config_sha256'] != core.sha(old_cfg_path):
        raise ValueError('original plan/config no longer match')
    if old_plan['script_sha256'] != core.sha(CORE_PATH) or old_plan['selected_windows_sha256'] != core.sha(original/'selected_windows.jsonl'):
        raise ValueError('original script or selected windows changed')
    if old_plan['directions_sha256'] != core.sha(original/'directions.npz'):
        raise ValueError('original supervised directions changed')
    coords_path = capture/'parameter_coordinates.json'
    if old_plan['coordinates_sha256'] != core.sha(coords_path):
        raise ValueError('coordinate layout changed')
    coords = read(coords_path)
    size = coords['selected_count']
    selection = read(original/'direction_selection.json')
    selected = defaultdict(list)
    for line in (original/'selected_windows.jsonl').read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        selected[row['sample_id']].append(row)
    answer_metadata = {x['sample_id']: x for x in selection['answers']}
    if len(answer_metadata) != len(selection['answers']) or set(answer_metadata) != set(selected):
        raise ValueError('original selected-answer list differs from span records')
    metadata = {}
    for path in (capture/'sequences').glob('*/metadata.json'):
        item = read(path)
        if item['sample_id'] in answer_metadata:
            if item['sample_id'] in metadata or item.get('status') != 'complete_sequence':
                raise ValueError('duplicate or incomplete captured answer')
            metadata[item['sample_id']] = (item, path.parent/'token_gradients.npy')
    if set(metadata) != set(answer_metadata):
        raise ValueError('a selected captured answer is missing')
    indexes = {}
    with gzip.open(analysis/'span_index.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in stream:
            item = json.loads(line)
            if item['sample_id'] not in answer_metadata:
                continue
            key = (item['sample_id'], item['start'], item['end'])
            if key in indexes:
                raise ValueError('duplicate original span index')
            indexes[key] = item['index']
    norms = np.load(analysis/'exact_by_step_v0_2/window_norms.npy', mmap_mode='r', allow_pickle=False)
    output.mkdir(parents=True)
    status = output/'status.json'
    core.atomic_json(status, {'status': 'preparing_random_spans'})
    try:
        direction_sums = {op: np.zeros(size, dtype=np.float64) for op in cfg['operations']}
        answer_counts = Counter()
        records = []
        answer_records = []
        with np.load(original/'directions.npz', allow_pickle=False) as source:
            original_directions = {op: source[op].copy().astype(np.float64) for op in cfg['operations']}
        for sid in sorted(answer_metadata):
            info, gradient_path = metadata[sid]
            original_spans = selected[sid]
            if (len(original_spans) != answer_metadata[sid]['selected_windows'] or
                    info['operation'] != answer_metadata[sid]['operation'] or
                    any(x['operation'] != info['operation'] or x['step'] != info['step'] for x in original_spans)):
                raise ValueError('selected-answer metadata mismatch')
            lengths = [x['length'] for x in original_spans]
            if any(not 5 <= n <= 15 for n in lengths):
                raise ValueError('source span outside allowed length range')
            seed = int(core.stable(cfg['random_span_seed'], sid, 'matched-length-spans')[:16], 16)
            intervals = sample_intervals(lengths, info['target_tokens']-1, random.Random(seed))
            raw = np.load(gradient_path, mmap_mode='r', allow_pickle=False)
            if raw.shape != (info['target_tokens'], size) or raw.dtype != np.float32:
                raise ValueError('captured gradients do not match parameter layout')
            if sorted(end-start for start, end in intervals) != sorted(lengths):
                raise ValueError('random span lengths differ from supervised selection')
            for i, (start, end) in enumerate(intervals):
                if start < 0 or end > info['target_tokens']-1:
                    raise ValueError('random span outside captured answer')
                if any(max(0, min(end, prior_end)-max(start, prior_start)) > 2
                       for prior_start, prior_end in intervals[:i]):
                    raise ValueError('random spans exceed allowed overlap')
            coefficients = np.zeros(info['target_tokens'], dtype=np.float64)
            original_intervals = {(x['start'], x['end']) for x in original_spans}
            for start, end in intervals:
                key = (sid, start, end)
                if key not in indexes:
                    raise ValueError('random interval missing from enumerated candidates')
                index = indexes[key]
                norm = float(norms[index])
                if not math.isfinite(norm) or norm <= 1e-20:
                    raise ValueError('zero or invalid random span norm')
                coefficients[start:end] += 1.0/(norm*len(intervals))
                records.append({'sample_id': sid, 'step': info['step'], 'operation': info['operation'],
                                'index': index, 'start': start, 'end': end, 'length': end-start,
                                'norm': norm, 'same_as_supervised_interval': (start, end) in original_intervals})
            answer_vector = np.zeros(size, dtype=np.float64)
            for i, coefficient in enumerate(coefficients):
                if coefficient:
                    answer_vector += coefficient*raw[i].astype(np.float64)
            if not np.isfinite(answer_vector).all():
                raise ValueError('nonfinite random span vector')
            direction_sums[info['operation']] += answer_vector
            answer_counts[info['operation']] += 1
            answer_records.append({'sample_id': sid, 'operation': info['operation'], 'step': info['step'],
                                   'window_count': len(intervals), 'lengths': sorted(lengths),
                                   'same_as_supervised_intervals': sum(x in original_intervals for x in intervals)})
            core.atomic_json(status, {'status': 'preparing_random_spans', 'answers_completed': len(answer_records),
                                      'updated_utc': datetime.now(timezone.utc).isoformat()})
            print('RANDOM_SPAN_ANSWER', len(answer_records), info['operation'], len(intervals), flush=True)
        if dict(answer_counts) != selection['answer_counts']:
            raise ValueError('random control answer counts differ')
        vectors = {op: core.unit(-direction_sums[op]/answer_counts[op], op).astype(np.float32)
                   for op in cfg['operations']}
        np.savez(output/'directions.npz', **vectors)
        with (output/'selected_windows.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        selection_result = {'answer_counts': dict(answer_counts),
             'selected_windows_by_operation': dict(Counter(r['operation'] for r in records)),
             'same_interval_as_supervised': sum(r['same_as_supervised_interval'] for r in records),
             'selected_window_count': len(records), 'answers': answer_records,
             'cosine_to_supervised_direction': {op: float(np.dot(vectors[op].astype(np.float64), original_directions[op]) /
                    (np.linalg.norm(vectors[op].astype(np.float64))*np.linalg.norm(original_directions[op]))) for op in cfg['operations']},
             'sampling': 'same answer, span count and length multiset; uniformly sampled nonnegative gap composition; max overlap 2',
             'limitations': cfg['limitations']}
        core.atomic_json(output/'direction_selection.json', selection_result)
        plan = dict(old_plan)
        plan.update({'status': 'prepared', 'config_sha256': core.sha(CONFIG), 'script_sha256': core.sha(CORE_PATH),
                     'control_script_sha256': core.sha(Path(__file__)),
                     'original_plan_sha256': core.sha(original/'plan.json'),
                     'original_selection_sha256': core.sha(original/'selected_windows.jsonl'),
                     'directions_sha256': core.sha(output/'directions.npz'),
                     'selected_windows_sha256': core.sha(output/'selected_windows.jsonl'),
                     'limitations': cfg['limitations']})
        core.atomic_json(output/'plan.json', plan)
        core.atomic_json(status, {'status': 'prepared', 'plan_sha256': core.sha(output/'plan.json')})
        print('RANDOM_SPAN_PREPARED', json.dumps({'answers': dict(answer_counts), 'spans': len(records),
              'same_interval_as_supervised': selection_result['same_interval_as_supervised'],
              'cosine': selection_result['cosine_to_supervised_direction']}), flush=True)
    except BaseException as exc:
        core.atomic_json(status, {'status': 'failed_preparing', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'arm', 'cross_prepare', 'cross_arm'])
    parser.add_argument('--operation')
    args = parser.parse_args()
    cfg = read(CONFIG)
    if args.action == 'prepare':
        prepare(cfg)
    elif args.action == 'arm':
        plan = read(ROOT/cfg['output_directory']/'plan.json')
        if (plan['control_script_sha256'] != core.sha(Path(__file__)) or
                plan['original_plan_sha256'] != core.sha(ROOT/cfg['original_experiment_directory']/'plan.json')):
            raise ValueError('control script or original training plan changed')
        core.CONFIG = CONFIG
        core.run_arm(cfg, args.operation, 'random_span_direction')
    else:
        cross = load_module('guided_random_span_cross', CROSS_PATH)
        cross.CONFIG = CROSS_CONFIG
        cross_cfg = read(CROSS_CONFIG)
        if args.action == 'cross_prepare':
            cross.prepare(cross_cfg)
            actual = ROOT/cross_cfg['output_directory']/'development_samples.jsonl'
            old = ROOT/'outputs/experiments/research_reset_v0_1/supervised_guided_cross_source_v0_1/development_samples.jsonl'
            if core.sha(actual) != core.sha(old):
                raise ValueError('cross-source samples do not exactly match the original experiment')
        else:
            cross.arm(cross_cfg, args.operation, 'random_span_direction')


if __name__ == '__main__':
    main()
