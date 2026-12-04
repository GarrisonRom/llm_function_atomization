#!/usr/bin/env python3
"""Segment recorded SFT token gradients, with length-matched boundary controls.

This is an end-to-end pilot, not a statistical or cognitive-process claim.
The model is not loaded and no training or model-generated text is produced.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/natural_gradient_span_pilot_v0_1.json'
LEGACY = ROOT / 'experiments/10_online_sft_token_gradients/discover_gradient_spans.py'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rng_for(seed, sample_id, control):
    key = hashlib.sha256((seed + '|' + sample_id + '|' + control).encode('utf8')).digest()
    return np.random.default_rng(int.from_bytes(key[:8], 'big'))


def random_length_control(legacy, info, prepared, cuts, cfg):
    lengths = np.diff(cuts)
    if len(lengths) < 2:
        return [], 0
    rng = rng_for(cfg['random_seed'], info['sample_id'], 'length_matched_boundaries')
    values, seen = [], set()
    for _ in range(cfg['random_control_repeats']):
        shuffled = rng.permutation(lengths)
        control = [0] + np.cumsum(shuffled).astype(int).tolist()
        seen.add(tuple(control))
        result, pairs = legacy.score(prepared['validation'], prepared['validation_available'], control)
        if result is not None and pairs:
            values.append(result)
    return values, len(seen)


def order_control(legacy, info, prepared, cfg):
    n = len(prepared['positions'])
    rng = rng_for(cfg['random_seed'], info['sample_id'], 'shuffle_token_order')
    values, counts = [], []
    for _ in range(cfg['permutation_control_repeats']):
        order = rng.permutation(n)
        train = prepared['train'][np.ix_(order, order)]
        validation = prepared['validation'][np.ix_(order, order)]
        available = prepared['validation_available'][order]
        cuts = legacy.partition(train, cfg['boundary_penalty'], cfg['minimum_reliable_tokens_per_segment'])
        score, pairs = legacy.score(validation, available, cuts)
        if score is not None and pairs:
            values.append(score)
            counts.append(len(cuts) - 1)
    return values, counts


def span_vectors(source, info, spans):
    sample = source/'sequences'/f"step_{info['step']:04d}_seq_{info['sequence_in_batch']:02d}"
    meta = json.loads((sample/'metadata.json').read_text(encoding='utf8'))
    if meta['sample_id'] != info['sample_id'] or meta['status'] != 'complete_sequence':
        raise ValueError('source sequence identity or completion mismatch')
    values = np.load(sample/'token_gradients.npy', mmap_mode='r')
    result = []
    for span in spans:
        a, b = span['token_start_inclusive'], span['token_end_exclusive']
        if b <= a:
            continue
        vector = np.sum(values[a:b], axis=0, dtype=np.float64)
        magnitude = float(np.linalg.norm(vector))
        if magnitude > 0 and np.isfinite(magnitude):
            result.append(vector / magnitude)
    return result


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source, dest = ROOT/cfg['source_capture'], ROOT/cfg['output_directory']
    if json.loads((dest/'feature_status.json').read_text(encoding='utf8'))['status'] != 'complete':
        raise ValueError('feature extraction is incomplete')
    output = dest/'segmentation'
    if output.exists():
        raise FileExistsError('refusing to overwrite pilot segmentation')
    capture = json.loads((source/'summary.json').read_text(encoding='utf8'))
    infos = [json.loads(line) for line in (dest/'features.jsonl').read_text(encoding='utf8').splitlines() if line]
    if capture['status'] != 'complete' or len(infos) != capture['completed_sequences']:
        raise ValueError('source inventory mismatch')
    if len(infos) != 16 or len({r['sample_id'] for r in infos}) != len(infos):
        raise ValueError('unexpected pilot record inventory')
    spec = importlib.util.spec_from_file_location('existing_span_primitives', LEGACY)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model_tokenizer'], local_files_only=True)
    output.mkdir()
    state = {'status': 'running', 'processed_sequences': 0}
    legacy.write_json(dest/'segmentation_status.json', state)
    started = time.monotonic()
    try:
        records, vectors = [], {}
        for info in infos:
            with np.load(dest/'features'/info['feature_file']) as f:
                data = {key: f[key] for key in f.files}
            prepared = legacy.prepare(info, data, cfg['relative_norm_floor'], cfg['absolute_norm_floor'])
            n = len(prepared['positions'])
            record = {**info, 'total_non_eos_tokens': prepared['total_tokens'], 'reliable_boundary_tokens': n,
                      'boundary_norm_floor': prepared['train_floor'], 'heldout_norm_floor': prepared['validation_floor']}
            if n < 2 * cfg['minimum_reliable_tokens_per_segment']:
                record.update({'status': 'insufficient_gradient_signal', 'spans': []})
            else:
                cuts = legacy.partition(prepared['train'], cfg['boundary_penalty'], cfg['minimum_reliable_tokens_per_segment'])
                value, pairs = legacy.score(prepared['validation'], prepared['validation_available'], cuts)
                controls, distinct = random_length_control(legacy, info, prepared, cuts, cfg)
                permutations, perm_counts = order_control(legacy, info, prepared, cfg)
                spans = legacy.to_token_spans(info, data, prepared, cuts, tokenizer)
                record.update({'status': 'eligible', 'segments': len(spans), 'reliable_token_cuts': cuts,
                    'spans': spans, 'heldout_layer_cohesion': value, 'heldout_token_pairs': pairs,
                    'length_matched_random_mean': float(np.mean(controls)) if controls else None,
                    'length_matched_random_distinct_partitions': distinct,
                    'length_matched_gain': float(value - np.mean(controls)) if value is not None and controls and distinct > 1 else None,
                    'permuted_order_cohesion_mean': float(np.mean(permutations)) if permutations else None,
                    'permuted_order_segments_mean': float(np.mean(perm_counts)) if perm_counts else None})
                vectors[info['sample_id']] = span_vectors(source, info, spans)
            records.append(record)
            state['processed_sequences'] += 1
            legacy.write_json(dest/'segmentation_status.json', state)
        pairs = []
        for i, a in enumerate(records):
            for b in records[i+1:]:
                if a['step'] != b['step']:
                    continue
                va, vb = vectors.get(a['sample_id'], []), vectors.get(b['sample_id'], [])
                if not va or not vb:
                    continue
                sims = [float(np.dot(x, y)) for x in va for y in vb]
                pairs.append({'step': a['step'], 'sample_a': a['sample_id'], 'sample_b': b['sample_id'],
                              'operation_a': a['operation'], 'operation_b': b['operation'],
                              'same_operation': a['operation'] == b['operation'],
                              'span_pairs': len(sims), 'mean_span_cosine': float(np.mean(sims))})
        with (output/'samples.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for item in records:
                out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        with (output/'within_step_sample_pairs.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for item in pairs:
                out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        same = [x['mean_span_cosine'] for x in pairs if x['same_operation']]
        different = [x['mean_span_cosine'] for x in pairs if not x['same_operation']]
        valid = [x for x in records if x['status'] == 'eligible']
        gains = [x['length_matched_gain'] for x in valid if x['length_matched_gain'] is not None]
        report = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
            'features_sha256': sha(dest/'features.jsonl'), 'capture_summary_sha256': sha(source/'summary.json'),
            'sequences': len(records), 'eligible_sequences': len(valid),
            'segments_by_sequence': dict(Counter(str(x['segments']) for x in valid)),
            'length_matched_control_informative_sequences': len(gains),
            'mean_length_matched_gain': float(np.mean(gains)) if gains else None,
            'within_step_same_function_pairs': len(same), 'within_step_different_function_pairs': len(different),
            'mean_same_function_sample_pair_cosine': float(np.mean(same)) if same else None,
            'mean_different_function_sample_pair_cosine': float(np.mean(different)) if different else None,
            'elapsed_seconds': round(time.monotonic()-started, 2), 'notes': cfg['notes']}
        legacy.write_json(output/'summary.json', report)
        state.update({'status': 'complete', 'elapsed_seconds': report['elapsed_seconds']})
        legacy.write_json(dest/'segmentation_status.json', state)
        print('NATURAL_SPAN_PILOT_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update({'status': 'failed', 'exception_type': type(exc).__name__, 'message': str(exc),
                      'traceback': traceback.format_exc()})
        legacy.write_json(dest/'segmentation_status.json', state)
        raise


if __name__ == '__main__':
    main()
