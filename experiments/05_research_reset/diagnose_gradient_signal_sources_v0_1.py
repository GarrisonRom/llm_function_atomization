#!/usr/bin/env python3
"""Examine target labels, token boundaries and reference-set sensitivity."""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_mcq_label_permutation_v0_1 as mcq
import intervene_gradient_update_matching_v0_1 as matching

old = matching.old
prior = matching.prior
diag = matching.diag
OPS = matching.OPS
SEED = matching.SEED
SAMPLE_SEED = 20261127
STEP = 512
LABELS = ('A', 'B', 'C', 'D')


def stats(values):
    vals = [float(v) for v in values if v is not None]
    return {'n': len(vals), 'mean': statistics.mean(vals) if vals else None,
            'median': statistics.median(vals) if vals else None,
            'min': min(vals) if vals else None, 'max': max(vals) if vals else None}


def sample_info(row):
    return {'sample_id': row['sample_id'], 'operation': row['operation'], 'task_kind': row['task_kind'],
            'language': row['language'], 'source_dataset': row['source']['dataset_id'],
            'group_keys': row.get('group_keys', [])}


def token_fractions(row, item, tokenizer):
    encoded = tokenizer(row['target'], add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded['input_ids']) != len(item['token_roles']):
        raise ValueError('annotation and tokenizer count mismatch')
    modified = {i for span in item['spans'] if span['role'] == 'modified_candidate'
                for i in range(span['start'], span['end'])}
    fractions = []
    for start, end in encoded['offset_mapping']:
        if not 0 <= start < end <= len(row['target']):
            fractions.append(0.0)
        else:
            fractions.append(sum(i in modified for i in range(start, end)) / (end-start))
    for fraction, role in zip(fractions, item['token_roles'], strict=True):
        if role == 'modified_candidate' and fraction != 1.0:
            raise ValueError('strict focus token fraction inconsistent')
    return fractions


def select_boundaries(train, annotations, tokenizer, seen):
    rng = random.Random(SAMPLE_SEED)
    pool = sorted((r for r in train if r['task_kind'] == 'python'), key=lambda r: r['sample_id'])
    rng.shuffle(pool)
    groups = {'strict_and_cross': [], 'cross_only': []}
    for row in pool:
        keys = prior.source_groups(row)
        if not keys or keys & seen:
            continue
        item = annotations[row['sample_id']]
        fractions = token_fractions(row, item, tokenizer)
        if not any(0.0 < x < 1.0 for x in fractions):
            continue
        strict = any(r == 'modified_candidate' for r in item['token_roles'])
        group = 'strict_and_cross' if strict else 'cross_only'
        if len(groups[group]) >= 16:
            continue
        groups[group].append((row, item, fractions))
        seen.update(keys)
        if all(len(v) == 16 for v in groups.values()):
            break
    if any(len(v) != 16 for v in groups.values()):
        raise ValueError('insufficient boundary examples')
    return groups


def select_references(train, annotations, seen):
    rng = random.Random(SAMPLE_SEED + 1)
    pools = {}
    for op, task in diag.CONTRACT:
        rows = sorted((r for r in train if r['operation'] == op and r['task_kind'] == task),
                      key=lambda r: r['sample_id'])
        rng.shuffle(rows)
        pools[(op, task)] = rows
    sets = []
    for set_i in range(4):
        selected = {op: [] for op in OPS}
        for op, task in diag.CONTRACT:
            quota = list(LABELS) if task == 'mcq' else [None] * (4 if op == 'choose' else 2)
            for wanted in quota:
                for row in pools[(op, task)]:
                    keys = prior.source_groups(row)
                    if not keys or keys & seen or (wanted is not None and row['target'] != wanted):
                        continue
                    item = annotations[row['sample_id']]
                    if not any(role in diag.FOCUS_ROLES[op] for role in item['token_roles']):
                        continue
                    selected[op].append((row, item))
                    seen.update(keys)
                    break
                else:
                    raise ValueError(f'insufficient reference: {set_i}/{op}/{task}/{wanted}')
        sets.append(selected)
    return sets


def boundary_gradients(model, params, tokenizer, cfg, row, item, fractions):
    losses, ids = prior.forward_losses(model, row, tokenizer, cfg)
    if len(ids) != len(fractions):
        raise ValueError('tokenized output mismatch')
    strict = [float(role == 'modified_candidate') for role in item['token_roles']]
    masks = {'inclusive': [float(x > 0) for x in fractions], 'fractional': fractions}
    if any(strict):
        masks['strict'] = strict
    masks['full'] = [1.0] * len(fractions) + [1.0]
    vectors = {}
    names = list(masks)
    for i, (name, weights) in enumerate(masks.items()):
        if len(weights) == len(fractions):
            weights = weights + [0.0]
        w = torch.tensor(weights, dtype=losses.dtype, device=losses.device)
        if float(w.sum()) <= 0:
            raise ValueError('empty candidate mask')
        loss = (losses * w).sum() / w.sum()
        gradients = torch.autograd.grad(loss, params, retain_graph=i+1 < len(names), allow_unused=True)
        vectors[name] = diag.vectorize(gradients, params)
    return vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    root_data = ROOT / cfg['data_directory']
    old_train = root_data / 'mixed_candidate_train.jsonl'
    old_manifest = json.loads((root_data / 'manifest.json').read_text(encoding='utf8'))
    view = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2/data'
    manifest = json.loads((view / 'manifest.json').read_text(encoding='utf8'))
    train_path = view / 'train.jsonl'
    ann_path = prior.ANNOTATIONS / 'annotations.jsonl'
    ann_summary = json.loads((prior.ANNOTATIONS / 'summary.json').read_text(encoding='utf8'))
    if (prior.sha(old_train) != old_manifest['sample_sha256']
            or manifest['train_sha256'] != prior.sha(train_path)
            or manifest['annotation_sha256'] != prior.sha(ann_path)
            or ann_summary['source_sha256'] != prior.sha(old_train)
            or ann_summary['config_sha256'] != prior.sha(prior.CONFIG)):
        raise ValueError('source provenance mismatch')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer required')
    for name, expected in ann_summary['tokenizer_file_sha256'].items():
        if prior.sha(ROOT / cfg['model'] / name) != expected:
            raise ValueError('tokenizer checksum mismatch')
    train = prior.read_jsonl(train_path)
    ann_rows = prior.read_jsonl(ann_path)
    annotations = {r['sample_id']: r for r in ann_rows}
    if len(annotations) != len(ann_rows):
        raise ValueError('duplicate annotations')
    dev = []
    for op in OPS:
        path = root_data / f'{op}_candidate_validation.jsonl'
        if prior.sha(path) != old_manifest['files'][path.name]['sha256']:
            raise ValueError('candidate development checksum mismatch')
        dev.extend(prior.read_jsonl(path))
    chosen = old.select(prior.read_jsonl(old_train), ann_rows, dev, tokenizer, cfg)
    probes = matching.fresh_probes(dev, chosen, tokenizer, cfg)
    seen = set()
    for records in [*chosen.values(), probes]:
        for row, _ in records:
            seen.update(prior.source_groups(row))
    questions = mcq.selected_rows(train, tokenizer, cfg['limits'])
    for row, *_ in questions:
        seen.update(prior.source_groups(row))
    boundary = select_boundaries(train, annotations, tokenizer, seen)
    references = select_references(train, annotations, seen)

    partial.mkdir(parents=True)
    started = time.perf_counter()
    cp = prior.SCM / 'adapters' / f'token_clip_seed{SEED}' / 'checkpoints' / f'step_{STEP:04d}'
    metadata = json.loads((cp / 'metadata.json').read_text(encoding='utf8'))
    saved = torch.load(cp / 'optimizer_rng.pt', map_location='cpu', weights_only=True)
    if metadata['step'] != STEP or saved['step'] != STEP or saved['seed'] != SEED:
        raise ValueError('checkpoint metadata mismatch')
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, cp / 'adapter', is_trainable=True).eval()
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    if not params:
        raise ValueError('no trainable parameters')
    report = {'status': 'running', 'checkpoint_step': STEP, 'training_seed': SEED, 'sampling_seed': SAMPLE_SEED,
        'training_view_sha256': prior.sha(train_path), 'annotations_sha256': prior.sha(ann_path),
        'checkpoint_adapter_sha256': prior.sha(cp/'adapter/adapter_model.safetensors'),
        'checkpoint_optimizer_sha256': prior.sha(cp/'optimizer_rng.pt'), 'script_sha256': prior.sha(Path(__file__)),
        'limitations': [
            'One historical checkpoint, one training seed, Q+V LoRA gradients, automatically derived roles.',
            'The checkpoint may have seen training samples; target-only wrong labels are artificial diagnostic interventions.',
            'Cross-example pairs reuse samples and differ in content, source, label, and model confidence.',
            'Character-overlap fractions are token weighting heuristics, not separable token-gradient causal shares.',
            'Output-side annotations cannot represent deletion of input characters by themselves.',
            'Reference groups differ in content and other properties even when task and some label counts are balanced.',
            'Reference-set NLL probes reuse one local update batch and candidate dev; they do not show generated correctness.',
            'No candidate label, span, or reference has been independently human-reviewed as part of this experiment.'
        ]}
    review = []

    # Same input and four target letters; only the original is the source label.
    questions_out, correct_vectors = [], []
    for row, *_ in questions:
        gradients, losses = {}, {}
        for label in LABELS:
            changed = dict(row)
            changed['target'] = label
            gradients[label], losses[label] = mcq.gradient(model, params, tokenizer, changed, cfg['limits'])
        target = row['target']
        correct_vectors.append(old.unit(gradients[target]))
        cosines = {label: diag.cosine(gradients[target], gradients[label]) for label in LABELS if label != target}
        questions_out.append({**sample_info(row), 'source_label': target, 'label_losses': losses,
            'correct_target_gradient_l2': float(torch.linalg.vector_norm(gradients[target])),
            'cosines_original_vs_wrong_target': cosines})
        review.append({'review_status': 'unreviewed', 'kind': 'mcq_label', **sample_info(row),
                       'instruction': row['instruction'], 'target': target})
    normalized = torch.stack(correct_vectors).to('cuda')
    similarities = (normalized @ normalized.T).cpu()
    categories = collections.defaultdict(list)
    for i, j in itertools.combinations(range(len(questions_out)), 2):
        a, b = questions_out[i], questions_out[j]
        label_cat = 'same_label' if a['source_label'] == b['source_label'] else 'different_label'
        source_cat = 'same_source' if a['source_dataset'] == b['source_dataset'] else 'different_source'
        categories[label_cat].append(float(similarities[i, j]))
        categories[label_cat + '/' + source_cat].append(float(similarities[i, j]))
    report['mcq'] = {'samples': questions_out,
        'same_input_wrong_target_cosines': stats([v for r in questions_out for v in r['cosines_original_vs_wrong_target'].values()]),
        'cross_question_correct_target_cosines': {key: stats(vals) for key, vals in sorted(categories.items())}}
    del normalized, similarities, correct_vectors
    print('SIGNAL_SOURCE_MCQ_COMPLETE', len(questions_out), round(time.perf_counter()-started, 1), flush=True)

    boundary_out = {}
    for group, records in boundary.items():
        summaries = []
        for row, item, fractions in records:
            vectors = boundary_gradients(model, params, tokenizer, cfg, row, item, fractions)
            comparisons = {left + '_vs_' + right: diag.cosine(vectors[left], vectors[right])
                           for left, right in itertools.combinations(vectors, 2)}
            summaries.append({**sample_info(row), 'strict_focus_tokens': sum(r == 'modified_candidate' for r in item['token_roles']),
                'partial_overlap_tokens': sum(0 < x < 1 for x in fractions),
                'nonzero_overlap_tokens': sum(x > 0 for x in fractions),
                'gradient_norms': {k: float(torch.linalg.vector_norm(v)) for k, v in vectors.items()},
                'cosines': comparisons})
            review.append({'review_status': 'unreviewed', 'kind': 'python_boundary', **sample_info(row),
                'original_code': row['context'].get('original_code'), 'target': row['target'],
                'candidate_spans': item['spans'], 'issues': item['issues'], 'token_roles': item['token_roles'],
                'heuristic_character_fractions': fractions})
        keys = sorted({key for item in summaries for key in item['cosines']})
        boundary_out[group] = {'samples': summaries,
            'cosines': {key: stats([item['cosines'].get(key) for item in summaries]) for key in keys}}
    report['boundary'] = boundary_out
    print('SIGNAL_SOURCE_BOUNDARY_COMPLETE', sum(len(x) for x in boundary.values()), round(time.perf_counter()-started, 1), flush=True)

    reference_sets = []
    for set_i, selected in enumerate(references):
        directions, task_dirs, records = {}, {}, []
        for op in OPS:
            grouped = collections.defaultdict(list)
            units = []
            for row, item in selected[op]:
                vec, _ = prior.get_gradients(model, params, row, item, tokenizer, cfg, need_full=False)
                u = old.unit(vec)
                grouped[row['task_kind']].append(u)
                units.append(u)
                records.append({**sample_info(row), 'target': row['target'] if row['task_kind'] == 'mcq' else None})
            directions[op] = old.unit(torch.stack(units).mean(dim=0))
            task_dirs[op] = {task: old.unit(torch.stack(vectors).mean(dim=0)) for task, vectors in grouped.items()}
        reference_sets.append({'directions': directions, 'task_dirs': task_dirs, 'samples': records})
        print('SIGNAL_SOURCE_REFERENCE_SET_COMPLETE', set_i, round(time.perf_counter()-started, 1), flush=True)
    set_cosines = {op: stats([diag.cosine(reference_sets[i]['directions'][op], reference_sets[j]['directions'][op])
                              for i, j in itertools.combinations(range(4), 2)]) for op in OPS}
    task_cosines = {op: [diag.cosine(*list(item['task_dirs'][op].values())) for item in reference_sets] for op in OPS}
    grouped = {op: [] for op in OPS}
    for row, _ in chosen['update0']:
        grouped[row['operation']].append(old.full_gradient(model, params, row, tokenizer, cfg))
    gradients = {op: torch.stack(grouped[op]).mean(dim=0) for op in OPS}
    ordinary = torch.stack([gradients[op] for op in OPS]).mean(dim=0)
    step, _ = matching.make_stepper(params, initial, saved, cfg)
    ordinary_delta, _ = step(ordinary)
    ordinary_probe = prior.evaluate(model, probes, tokenizer, cfg)
    outcomes = []
    for set_i, item in enumerate(reference_sets):
        projected = old.scale_norm(old.project_groups(gradients, item['directions'], {op: op for op in OPS}), ordinary)
        delta, _ = step(projected)
        probe = prior.evaluate(model, probes, tokenizer, cfg)
        outcomes.append({'set': set_i, 'samples': item['samples'],
            'gradient_cosine_to_ordinary': diag.cosine(projected, ordinary),
            'actual_update_angle_to_ordinary_radians': matching.angle(delta, ordinary_delta),
            'actual_update_l2': float(torch.linalg.vector_norm(delta.double())), 'probe': probe})
        del delta, projected
    report['reference_sensitivity'] = {'between_set_cosines': set_cosines, 'within_set_subtask_cosines': task_cosines,
        'ordinary_probe': ordinary_probe, 'sets': outcomes,
        'probe_ids': [r['sample_id'] for r, _ in probes], 'update_ids': [r['sample_id'] for r, _ in chosen['update0']]}
    print('SIGNAL_SOURCE_REFERENCE_EVALUATION_COMPLETE', round(time.perf_counter()-started, 1), flush=True)

    with (partial/'review_candidates.jsonl').open('x', encoding='utf8', newline='\n') as h:
        for row in review:
            h.write(json.dumps(row, ensure_ascii=False) + '\n')
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter()-started,
                   'review_candidates_sha256': prior.sha(partial/'review_candidates.jsonl'),
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})
    (partial/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('SIGNAL_SOURCE_COMPLETE', dest, prior.sha(dest/'summary.json'), flush=True)


if __name__ == '__main__':
    main()
