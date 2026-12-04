#!/usr/bin/env python3
"""Same-checkpoint gradients for controlled function/content/format pairs."""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import build_controlled_function_gradient_v0_1 as build
import intervene_function_gradients_v0_1 as prior

OPS = build.OPERATIONS
FIELDS = build.FIELDS
VIEWS = ('full',) + FIELDS
STEP = 512
SEED = 20261117
DATA = ROOT/'outputs/experiments/research_reset_v0_1/controlled_function_gradient_v0_1/data'
ZERO_THRESHOLD = 1e-20


def describe(values):
    valid = [float(x) for x in values if x is not None]
    return {'count': len(valid), 'missing': len(values)-len(valid),
            'mean': statistics.mean(valid) if valid else None,
            'median': statistics.median(valid) if valid else None,
            'min': min(valid) if valid else None, 'max': max(valid) if valid else None}


def unit(vector):
    norm = float(torch.linalg.vector_norm(vector))
    return None if norm <= ZERO_THRESHOLD else vector / norm


def cosine(a, b):
    return None if a is None or b is None else prior.diag.cosine(a, b)


def token_weights(row, tokenizer):
    tokenized = tokenizer(row['target'], add_special_tokens=False, return_offsets_mapping=True)
    offsets = tokenized['offset_mapping']
    if tokenized['input_ids'] != tokenizer.encode(row['target'], add_special_tokens=False):
        raise ValueError('tokenization mismatch')
    weights = {field: [] for field in FIELDS}
    entries = []
    for token_id, (start, end) in zip(tokenized['input_ids'], offsets, strict=True):
        if not 0 <= start <= end <= len(row['target']):
            raise ValueError('invalid tokenizer offsets')
        fractions = {}
        for field in FIELDS:
            span = row['spans'][field]
            overlap = max(0, min(end, span['end']) - max(start, span['start']))
            fraction = overlap / (end-start) if end > start else 0.0
            weights[field].append(fraction)
            fractions[field] = fraction
        entries.append({'id': token_id, 'start': start, 'end': end,
                        'text': row['target'][start:end], 'fractions': fractions})
    if any(not any(x > 0 for x in weights[field]) for field in FIELDS):
        raise ValueError('a nonempty field has no overlapping token')
    coverage = {field: {'strict_tokens': sum(x == 1.0 for x in weights[field]),
                         'cross_boundary_tokens': sum(0.0 < x < 1.0 for x in weights[field]),
                         'inclusive_tokens': sum(x > 0 for x in weights[field])} for field in FIELDS}
    return tokenized['input_ids'], weights, coverage, entries


def gradients_for_row(model, params, tokenizer, cfg, row):
    ids, fractions, coverage, offsets = token_weights(row, tokenizer)
    encoded = prior.common.tokenized(tokenizer, row, row['target'], cfg['limits'])
    prompt_n = encoded['prompt_len']
    if encoded['input_ids'][prompt_n:] != ids + [tokenizer.eos_token_id]:
        raise ValueError('training target ids and offset ids differ')
    if len(ids) + 1 > cfg['limits']['max_target_tokens']:
        raise ValueError('target exceeds token limit')
    inputs = torch.tensor([encoded['input_ids']], dtype=torch.long, device='cuda')
    targets = torch.tensor(encoded['input_ids'][prompt_n:], dtype=torch.long, device='cuda')
    logits = model(input_ids=inputs, use_cache=False).logits[0, prompt_n-1:prompt_n-1+len(targets), :].float()
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
    masks = {'full': [1.0] * (len(ids)+1)}
    for field in FIELDS:
        masks[field] = [float(x > 0) for x in fractions[field]] + [0.0]
    if row['variant'] == 'baseline':
        strict = [float(x == 1.0) for x in fractions['result']] + [0.0]
        if sum(strict) > 0:
            masks['result_strict'] = strict
        masks['result_fractional'] = fractions['result'] + [0.0]
    vectors, numbers = {}, {}
    for n, (name, mask) in enumerate(masks.items()):
        w = torch.tensor(mask, device='cuda', dtype=losses.dtype)
        if float(w.sum()) <= 0:
            raise ValueError('zero mask should be omitted')
        loss = (losses * w).sum() / w.sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError('non-finite loss')
        grads = torch.autograd.grad(loss, params, retain_graph=n+1 < len(masks), allow_unused=True)
        vector = prior.diag.vectorize(grads, params)
        norm = float(torch.linalg.vector_norm(vector))
        numbers[name] = {'loss': float(loss.detach()), 'gradient_l2': norm, 'near_zero': norm <= ZERO_THRESHOLD}
        vectors[name] = vector if norm > ZERO_THRESHOLD else None
    if row['variant'] == 'baseline' and 'result_strict' not in masks:
        numbers['result_strict'] = {'loss': None, 'gradient_l2': None, 'near_zero': None,
                                    'missing_reason': 'no_fully_contained_token'}
        vectors['result_strict'] = None
    del logits, losses, inputs, targets
    return vectors, numbers, coverage, offsets


def summarize_pairs(pairs):
    grouped = collections.defaultdict(list)
    groupwise = collections.defaultdict(list)
    for pair in pairs:
        for view, value in pair['cosines'].items():
            key = pair['comparison'] + '/' + pair['subcategory'] + '/' + view
            grouped[key].append(value)
            groupwise[(key, pair['group_id'])].append(value)
    result = {}
    for key, vals in sorted(grouped.items()):
        per_group = [statistics.mean([x for x in vs if x is not None])
                     for (k, _), vs in groupwise.items() if k == key and any(x is not None for x in vs)]
        result[key] = {'pair_observations': describe(vals), 'group_means': describe(per_group)}
    return result


def reference_scores(vec, refs, op):
    scores = {other: cosine(vec, refs[other]) for other in OPS}
    def winner(choices):
        values = [(name, scores[name]) for name in choices if scores[name] is not None]
        if len(values) != len(choices):
            return None, 'missing'
        top = max(v for _, v in values)
        winners = [name for name, value in values if abs(value-top) <= 1e-12]
        return (winners[0] == op, 'unique') if len(winners) == 1 else (None, 'tie')
    all_correct, all_status = winner(OPS)
    shared = ('produce', 'choose', 'change')
    shared_correct, shared_status = winner(shared) if op in shared else (None, 'not_applicable')
    return {'cosines': scores, 'top1_all_correct': all_correct, 'top1_all_status': all_status,
            'top1_shared_target_correct': shared_correct, 'top1_shared_target_status': shared_status}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT / destination
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    if (manifest['status'] != 'complete' or manifest['samples_sha256'] != build.sha(DATA/'samples.jsonl')
            or manifest['builder_sha256'] != build.sha(Path(build.__file__))
            or manifest['protocol_sha256'] != build.sha(build.PROTOCOL)):
        raise ValueError('data, builder, or pre-run protocol checksum mismatch')
    rows = prior.read_jsonl(DATA/'samples.jsonl')
    checks = build.validate_rows(rows)
    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model'], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer required')
    ann_summary = json.loads((prior.ANNOTATIONS/'summary.json').read_text(encoding='utf8'))
    for name, expected in ann_summary['tokenizer_file_sha256'].items():
        if prior.sha(ROOT/cfg['model']/name) != expected:
            raise ValueError('tokenizer changed: ' + name)
    checkpoint = prior.SCM/'adapters'/f'token_clip_seed{SEED}'/'checkpoints'/f'step_{STEP:04d}'
    metadata = json.loads((checkpoint/'metadata.json').read_text(encoding='utf8'))
    saved = torch.load(checkpoint/'optimizer_rng.pt', map_location='cpu', weights_only=True)
    if metadata['step'] != STEP or saved['step'] != STEP or saved['seed'] != SEED:
        raise ValueError('checkpoint metadata mismatch')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'], local_files_only=True,
             torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, checkpoint/'adapter', is_trainable=True).eval()
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in named):
        raise ValueError('unexpected trainable parameters')
    params = [p for _, p in named]
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['group_id']].append(row)
    ordered_groups = sorted(grouped, key=lambda group: (grouped[group][0]['split'] != 'reference', group))
    ref_sums = {view: {op: None for op in OPS} for view in VIEWS}
    ref_counts = {view: {op: 0 for op in OPS} for view in VIEWS}
    refs = None
    all_pairs, alignments = [], []
    coverage_total = {field: collections.Counter() for field in FIELDS}
    missing_zero = collections.Counter()
    sample_metrics_path = partial/'sample_metrics.jsonl'
    with sample_metrics_path.open('x', encoding='utf8', newline='\n') as sample_out:
        for group_no, group in enumerate(ordered_groups):
            these = grouped[group]
            split = these[0]['split']
            if split == 'development' and refs is None:
                refs = {view: {op: unit(ref_sums[view][op]) if ref_sums[view][op] is not None else None
                               for op in OPS} for view in VIEWS}
            cache = {}
            for row in these:
                vectors, numbers, coverage, offsets = gradients_for_row(model, params, tokenizer, cfg, row)
                cache[(row['operation'], row['variant'])] = vectors
                for name, item in numbers.items():
                    if item['near_zero'] is True:
                        missing_zero[name] += 1
                for field in FIELDS:
                    c = coverage[field]
                    coverage_total[field]['rows'] += 1
                    coverage_total[field]['rows_without_strict'] += int(c['strict_tokens'] == 0)
                    coverage_total[field]['rows_with_cross_boundary'] += int(c['cross_boundary_tokens'] > 0)
                    coverage_total[field]['strict_tokens'] += c['strict_tokens']
                    coverage_total[field]['cross_boundary_tokens'] += c['cross_boundary_tokens']
                    coverage_total[field]['inclusive_tokens'] += c['inclusive_tokens']
                entry = {'sample_id': row['sample_id'], 'group_id': group, 'split': split,
                         'operation': row['operation'], 'variant': row['variant'], 'gradients': numbers,
                         'coverage': coverage, 'tokens': offsets}
                sample_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
            sample_out.flush()
            def add_pair(category, subcategory, left, right, a, b):
                all_pairs.append({'group_id': group, 'split': split, 'comparison': category,
                                  'subcategory': subcategory, 'left_id': a['sample_id'], 'right_id': b['sample_id'],
                                  'target_exactly_same': a['target'] == b['target'],
                                  'instruction_exactly_same': a['instruction'] == b['instruction'],
                                  'cosines': {view: cosine(left[view], right[view]) for view in VIEWS}})
            index = {(row['operation'], row['variant']): row for row in these}
            for left_op, right_op in itertools.combinations(OPS, 2):
                subtype = 'same_target_shared_ops' if 'judge' not in (left_op, right_op) else 'judge_vs_other'
                add_pair('operation', subtype, cache[(left_op, 'baseline')], cache[(right_op, 'baseline')],
                         index[(left_op, 'baseline')], index[(right_op, 'baseline')])
            for op in OPS:
                for variant in ('content', 'rename', 'serialization'):
                    add_pair(variant, op, cache[(op, 'baseline')], cache[(op, variant)],
                             index[(op, 'baseline')], index[(op, variant)])
                v = cache[(op, 'baseline')]
                all_pairs.append({'group_id': group, 'split': split, 'comparison': 'boundary', 'subcategory': op,
                    'left_id': index[(op, 'baseline')]['sample_id'], 'right_id': index[(op, 'baseline')]['sample_id'],
                    'target_exactly_same': True, 'instruction_exactly_same': True,
                    'cosines': {'strict_vs_inclusive': cosine(v['result_strict'], v['result']),
                                'fractional_vs_inclusive': cosine(v['result_fractional'], v['result']),
                                'strict_vs_fractional': cosine(v['result_strict'], v['result_fractional'])}})
                all_pairs.append({'group_id': group, 'split': split, 'comparison': 'field', 'subcategory': op,
                    'left_id': index[(op, 'baseline')]['sample_id'], 'right_id': index[(op, 'baseline')]['sample_id'],
                    'target_exactly_same': True, 'instruction_exactly_same': True,
                    'cosines': {'full_vs_result': cosine(v['full'], v['result']),
                                'full_vs_evidence': cosine(v['full'], v['evidence']),
                                'full_vs_reason': cosine(v['full'], v['reason']),
                                'result_vs_evidence': cosine(v['result'], v['evidence']),
                                'result_vs_reason': cosine(v['result'], v['reason']),
                                'evidence_vs_reason': cosine(v['evidence'], v['reason'])}})
                for view in VIEWS:
                    vec = unit(v[view]) if v[view] is not None else None
                    if split == 'reference' and vec is not None:
                        if ref_sums[view][op] is None:
                            ref_sums[view][op] = vec.clone()
                        else:
                            ref_sums[view][op].add_(vec)
                        ref_counts[view][op] += 1
                    elif split == 'development':
                        alignments.append({'group_id': group, 'sample_id': index[(op, 'baseline')]['sample_id'],
                                           'operation': op, 'view': view, **reference_scores(vec, refs[view], op)})
            del cache
            if (group_no+1) % 4 == 0 or group_no+1 == len(ordered_groups):
                print('CONTROLLED_GROUPS', group_no+1, '/', len(ordered_groups), split,
                      'seconds', round(time.perf_counter()-started, 1), flush=True)
    with (partial/'pairs.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in all_pairs:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (partial/'reference_alignment.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in alignments:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    matrix, rank = {}, {}
    for view in VIEWS:
        matrix[view], rank[view] = {}, {}
        for op in OPS:
            selected = [item for item in alignments if item['view'] == view and item['operation'] == op]
            matrix[view][op] = {ref: describe([item['cosines'][ref] for item in selected]) for ref in OPS}
            rank[view][op] = {}
            for mode in ('all', 'shared_target'):
                values = [item[f'top1_{mode}_correct'] for item in selected if item[f'top1_{mode}_status'] != 'not_applicable']
                rank[view][op][mode] = {'correct': sum(x is True for x in values),
                                         'wrong': sum(x is False for x in values),
                                         'missing_or_tie': sum(x is None for x in values)}
    report = {'status': 'complete', 'model': cfg['model'], 'checkpoint_step': STEP, 'training_seed': SEED,
        'data_checks': checks, 'data_manifest_sha256': build.sha(DATA/'manifest.json'),
        'samples_sha256': build.sha(DATA/'samples.jsonl'), 'protocol_sha256': build.sha(build.PROTOCOL),
        'script_sha256': build.sha(Path(__file__)), 'config_sha256': prior.sha(prior.CONFIG),
        'checkpoint_adapter_sha256': prior.sha(checkpoint/'adapter/adapter_model.safetensors'),
        'checkpoint_optimizer_sha256': prior.sha(checkpoint/'optimizer_rng.pt'),
        'sample_metrics_sha256': build.sha(sample_metrics_path), 'pairs_sha256': build.sha(partial/'pairs.jsonl'),
        'reference_alignment_sha256': build.sha(partial/'reference_alignment.jsonl'),
        'trainable_parameters': sum(p.numel() for p in params), 'reference_counts': ref_counts,
        'coverage': {field: dict(counts) for field, counts in coverage_total.items()},
        'near_zero_gradient_counts': dict(missing_zero), 'pair_summaries': summarize_pairs(all_pairs),
        'reference_alignment_matrix': matrix, 'reference_top1': rank,
        'elapsed_seconds': time.perf_counter()-started, 'gpu': torch.cuda.get_device_name(0),
        'max_gpu_gib': torch.cuda.max_memory_allocated()/1024**3,
        'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
        'limitations': ['Single model, seed, checkpoint, tokenizer and Q+V parameter basis.',
            '64 distinct synthetic groups; within-group pairs are dependent and domains share a template.',
            'Operation changes also change instructions and sometimes the draft, not only an abstract function.',
            'Judge target labels differ; shared-output comparisons are restricted to Produce, Choose, Change.',
            'Rename jointly changes input and output; serialization also changes autoregressive prefixes.',
            'Offsets are automated and unreviewed; overlap fraction is a loss-weight heuristic.',
            'Reference alignment or reference NLL alone is not generated task performance or a causal mediator.']}
    (partial/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('CONTROLLED_DIAGNOSTIC_COMPLETE', destination, build.sha(destination/'summary.json'), flush=True)


if __name__ == '__main__':
    main()
