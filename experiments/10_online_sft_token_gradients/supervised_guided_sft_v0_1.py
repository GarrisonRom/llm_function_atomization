#!/usr/bin/env python3
"""Use classifier-selected online-SFT span gradients to steer matched SFT runs.

The classifier selects windows; it does not provide the training direction.
Directions are equal-answer averages of recorded token-gradient sums.  Only
the actual AdamW increment is rotated; sample and token losses are untouched.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/supervised_guided_sft_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stable(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode('utf8')).hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.partial.' + str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def read_gzip(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def unit(vector, description):
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not math.isfinite(norm) or norm < 1e-15:
        raise ValueError('zero or nonfinite ' + description)
    return vector / norm


def load_cfg():
    cfg = read_json(CONFIG)
    if (cfg['minimum_span_tokens'], cfg['maximum_span_tokens'], cfg['maximum_selected_overlap_tokens']) != (5, 15, 2):
        raise ValueError('window contract differs from user request')
    if cfg['gpu_max_memory_fraction'] > .4 or cfg['disk_min_remaining_gib'] < 35:
        raise ValueError('resource contract invalid')
    return cfg


def build_directions(cfg, dest, capture, analysis, classifier, coords):
    """Filter all windows using per-step held-out predictions, then sum g_i."""
    size = coords['selected_count']
    norms = np.load(analysis / 'exact_by_step_v0_2/window_norms.npy', mmap_mode='r', allow_pickle=False)
    sequences = {}
    for path in sorted((capture / 'sequences').glob('*/metadata.json')):
        meta = read_json(path)
        if meta.get('status') != 'complete_sequence' or meta['sample_id'] in sequences:
            raise ValueError('bad or duplicate capture metadata')
        sequences[meta['sample_id']] = (meta, path.parent / 'token_gradients.npy')
    if len(sequences) != 256:
        raise ValueError('expected 256 original captured sequences')
    predictions = {}
    for step in cfg['selection_steps']:
        path = classifier / f'step_{step:04d}' / 'window_predictions.jsonl.gz'
        for row in read_gzip(path):
            if row['partition'] != cfg['selection_partition']:
                continue
            if row['index'] in predictions:
                raise ValueError('duplicate window prediction index')
            predictions[row['index']] = row
    candidates = defaultdict(list)
    matched_prediction_indices = set()
    for rec in read_gzip(analysis / 'span_index.jsonl.gz'):
        pred = predictions.get(rec['index'])
        if pred is None:
            continue
        matched_prediction_indices.add(rec['index'])
        sid = rec['sample_id']
        meta, _ = sequences[sid]
        if (rec['step'] != meta['step'] or rec['analysis_partition'] != cfg['selection_partition'] or
                pred['sample_id'] != sid or pred['whole_answer_weak_label'] != meta['operation'] or
                rec['operation'] != meta['operation'] or rec['end'] > meta['target_tokens'] - 1 or
                rec['start'] < 0 or rec['length'] != rec['end'] - rec['start'] or
                not 5 <= rec['end'] - rec['start'] <= 15):
            raise ValueError('window and source metadata disagree')
        if pred['predicted'] != meta['operation']:
            continue
        op_index = cfg['operations'].index(meta['operation'])
        scores = pred['logits']
        margin = float(scores[op_index] - max(scores[k] for k in range(4) if k != op_index))
        if not math.isfinite(margin) or margin <= 0:
            raise ValueError('invalid selected classification margin')
        norm = float(norms[rec['index']])
        if not math.isfinite(norm) or norm <= 1e-20:
            raise ValueError('invalid selected span gradient norm')
        candidates[sid].append({'index': rec['index'], 'start': rec['start'], 'end': rec['end'],
                                'length': rec['end'] - rec['start'], 'margin': margin, 'norm': norm})
    if matched_prediction_indices != set(predictions):
        raise ValueError('some classifier holdout predictions lack matching window indices')
    direction_sums = {op: np.zeros(size, dtype=np.float64) for op in cfg['operations']}
    answer_counts = Counter()
    records = []
    per_answer = []
    (dest / 'answer_directions').mkdir()
    for sid in sorted(candidates):
        meta, path = sequences[sid]
        ordered = sorted(candidates[sid], key=lambda r: (-r['margin'], r['start'], r['end']))
        chosen = []
        for rec in ordered:
            if all(max(0, min(rec['end'], prior['end']) - max(rec['start'], prior['start'])) <=
                   cfg['maximum_selected_overlap_tokens'] for prior in chosen):
                chosen.append(rec)
        if not chosen:
            continue
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
        if raw.shape != (meta['target_tokens'], size) or raw.dtype != np.float32:
            raise ValueError('token gradient array does not match metadata')
        coefficients = np.zeros(meta['target_tokens'], dtype=np.float64)
        for rec in chosen:
            coefficients[rec['start']:rec['end']] += 1.0 / (rec['norm'] * len(chosen))
            records.append({'sample_id': sid, 'step': meta['step'], 'operation': meta['operation'], **rec})
        answer = np.zeros(size, dtype=np.float64)
        for i, coefficient in enumerate(coefficients):
            if coefficient:
                answer += coefficient * raw[i].astype(np.float64)
        if not np.isfinite(answer).all():
            raise ValueError('nonfinite answer gradient direction')
        direction_sums[meta['operation']] += answer
        answer_counts[meta['operation']] += 1
        answer_filename = stable(sid) + '.npy'
        np.save(dest / 'answer_directions' / answer_filename, answer.astype(np.float32))
        per_answer.append({'sample_id': sid, 'step': meta['step'], 'operation': meta['operation'],
                           'candidates_correct_label': len(ordered), 'selected_windows': len(chosen),
                           'answer_vector_norm': float(np.linalg.norm(answer)),
                           'answer_direction_file': 'answer_directions/' + answer_filename})
        atomic_json(dest / 'status.json', {'status': 'preparing_directions', 'answers_completed': len(per_answer),
                                          'answer_counts': dict(answer_counts),
                                          'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('DIRECTION_ANSWER', len(per_answer), sid, len(chosen), flush=True)
    if any(answer_counts[op] < cfg['minimum_valid_answers_per_operation'] for op in cfg['operations']):
        raise ValueError('insufficient answers with classifier-supported windows: ' + str(answer_counts))
    vectors = {}
    for op in cfg['operations']:
        vec = -direction_sums[op] / answer_counts[op]
        vectors[op] = unit(vec, 'functional direction ' + op).astype(np.float32)
    np.savez(dest / 'directions.npz', **vectors)
    with (dest / 'selected_windows.jsonl').open('x', encoding='utf8', newline='\n') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    eligible = {sid for sid, (meta, _) in sequences.items() if meta['step'] in cfg['selection_steps']
                and meta['analysis_partition'] == cfg['selection_partition']}
    atomic_json(dest / 'direction_selection.json', {
        'answer_counts': dict(answer_counts), 'selected_windows_by_operation': dict(Counter(r['operation'] for r in records)),
        'eligible_answers': len(eligible), 'answers_with_no_positive_window': sorted(eligible - set(candidates)),
        'answers': per_answer, 'direction_cosines': {a: {b: float(vectors[a] @ vectors[b]) for b in cfg['operations']}
                                                    for a in cfg['operations']},
        'selection': 'correct weak class and positive class margin; rank margin; greedily keep pairwise overlap <= 2',
        'direction': cfg['direction_definition'],
        'limitations': cfg['limitations'],
    })
    return sequences


def load_data(cfg, sequences):
    folder = ROOT / cfg['dataset_directory']
    manifest = read_json(folder / 'manifest.json')
    rows = {}
    for split in ('candidate_train', 'candidate_validation'):
        entry = manifest['selection'][split]
        path = folder / entry['file']
        if sha(path) != entry['sha256']:
            raise ValueError('dataset hash mismatch: ' + split)
        data = list(read_gzip(path))
        if len(data) != entry['rows']:
            raise ValueError('dataset count mismatch: ' + split)
        for row in data:
            if row['split'] != split or row['operation'] not in cfg['operations']:
                raise ValueError('invalid source data split or label')
            enc = row['tokenized']
            if not 0 < enc['prompt_length'] < len(enc['input_ids']):
                raise ValueError('empty prompt or target')
        rows[split] = data
    source_groups = {meta['pair_id'] for meta, _ in sequences.values()}
    if len(source_groups) != len(sequences):
        raise ValueError('duplicate original context groups')
    used = set(source_groups)
    plan = {'training': {}, 'validation': {}}
    for partition, key, count in [('training', 'candidate_train', cfg['train_answers_per_operation']),
                                  ('validation', 'candidate_validation', cfg['validation_answers_per_operation'])]:
        for op in cfg['operations']:
            pool = [r for r in rows[key] if r['operation'] == op and r['context_group'] not in used]
            pool.sort(key=lambda r: stable(cfg['seed'], partition, op, r['sample_id']))
            selected = pool[:count]
            if len(selected) != count:
                raise ValueError('insufficient disjoint data for ' + partition + '/' + op)
            for row in selected:
                if row['context_group'] in used:
                    raise ValueError('context group reused across partitions or functions')
                used.add(row['context_group'])
            plan[partition][op] = [{'sample_id': r['sample_id'], 'context_group': r['context_group']} for r in selected]
    plan['data_manifest_sha256'] = sha(folder / 'manifest.json')
    plan['files'] = {key: manifest['selection'][key]['sha256'] for key in rows}
    plan['original_capture_context_groups_excluded'] = len(source_groups)
    plan['limitations'] = cfg['limitations']
    return plan


def prepare(cfg):
    dest = ROOT / cfg['output_directory']
    capture = ROOT / cfg['capture_directory']
    analysis = ROOT / cfg['analysis_directory']
    classifier = ROOT / cfg['classifier_directory']
    if dest.exists():
        raise FileExistsError('refusing to overwrite ' + str(dest))
    if shutil.disk_usage(dest.parent).free < cfg['disk_min_remaining_gib'] * 1024**3:
        raise RuntimeError('disk reserve unavailable')
    if read_json(capture / 'summary.json')['status'] != 'complete' or read_json(classifier / 'summary.json')['status'] != 'complete':
        raise ValueError('capture or classifier incomplete')
    coords = read_json(capture / 'parameter_coordinates.json')
    if coords['selected_count'] != coords['total_trainable_count'] or coords['selected_count'] != 1605632:
        raise ValueError('unexpected LoRA coordinates')
    dest.mkdir(parents=True)
    state = dest / 'status.json'
    atomic_json(state, {'status': 'preparing', 'updated_utc': datetime.now(timezone.utc).isoformat()})
    try:
        sequences = build_directions(cfg, dest, capture, analysis, classifier, coords)
        plan = load_data(cfg, sequences)
        plan.update({'status': 'prepared', 'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                     'coordinates_sha256': sha(capture / 'parameter_coordinates.json'),
                     'starting_adapter_sha256': sha(ROOT / cfg['starting_adapter'] / 'adapter_model.safetensors'),
                     'directions_sha256': sha(dest / 'directions.npz'),
                     'selected_windows_sha256': sha(dest / 'selected_windows.jsonl')})
        atomic_json(dest / 'plan.json', plan)
        atomic_json(state, {'status': 'prepared', 'plan_sha256': sha(dest / 'plan.json')})
        print('DIRECTIONS_PREPARED', json.dumps(read_json(dest / 'direction_selection.json')['answer_counts']), flush=True)
    except BaseException as exc:
        atomic_json(state, {'status': 'failed_preparing', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


def rows_for_plan(cfg, plan, partition, op):
    split = 'candidate_train' if partition == 'training' else 'candidate_validation'
    file = ROOT / cfg['dataset_directory'] / (split + '.jsonl.gz')
    if sha(file) != plan['files'][split]:
        raise ValueError('dataset changed after plan')
    wanted = plan[partition][op]
    ids = [x['sample_id'] for x in wanted]
    found = {r['sample_id']: r for r in read_gzip(file) if r['sample_id'] in set(ids)}
    if len(found) != len(ids) or len(ids) != len(set(ids)):
        raise ValueError('planned data missing or duplicated')
    for row in wanted:
        if found[row['sample_id']]['context_group'] != row['context_group']:
            raise ValueError('context group changed')
    return [found[sid] for sid in ids]


def model_loss(model, row):
    enc = row['tokenized']
    ids = enc['input_ids']
    prompt = enc['prompt_length']
    inputs = torch.tensor([ids], device='cuda', dtype=torch.long)
    output = model(input_ids=inputs, use_cache=False)
    logits = output.logits[0, prompt - 1:len(ids) - 1].float()
    target = inputs[0, prompt:]
    if logits.shape[0] != target.numel():
        raise ValueError('target token alignment mismatch')
    loss = F.cross_entropy(logits, target, reduction='mean')
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite language model loss')
    return loss


def model_and_parameters(cfg, coords):
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
               torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, ROOT / cfg['starting_adapter'], is_trainable=True)
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if len(named) != len(coords['coordinates']):
        raise ValueError('trainable parameter count differs from recorded coordinates')
    for (name, param), info in zip(named, coords['coordinates'], strict=True):
        if name != info['name'] or list(param.shape) != info['shape']:
            raise ValueError('trainable parameter layout differs from recorded coordinates')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model, [p for _, p in named]


def flatten(params):
    return torch.cat([p.detach().float().reshape(-1) for p in params])


def copy_vector(params, vector):
    cursor = 0
    with torch.no_grad():
        for p in params:
            end = cursor + p.numel()
            p.copy_(vector[cursor:end].view_as(p).to(p.dtype))
            cursor = end
    if cursor != vector.numel():
        raise ValueError('flat parameter vector length mismatch')


def make_random_direction(target, coords, seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    out = torch.zeros_like(target)
    for block in coords['coordinates']:
        a, b = block['start'], block['end']
        wanted = torch.linalg.vector_norm(target[a:b])
        if float(wanted) == 0:
            continue
        value = torch.randn((b - a,), generator=gen, device='cuda', dtype=torch.float32)
        out[a:b] = value * (wanted / torch.linalg.vector_norm(value))
    if abs(float(torch.linalg.vector_norm(out)) - 1) > 1e-5:
        raise ValueError('random direction norm mismatch')
    return out


def rotate_increment(delta, direction, angle):
    magnitude = torch.linalg.vector_norm(delta)
    if not bool(torch.isfinite(magnitude)) or float(magnitude) < 1e-15:
        raise ValueError('invalid AdamW increment')
    u = delta / magnitude
    dot = torch.dot(u, direction).clamp(-1., 1.)
    tangent = direction - dot * u
    tangent_norm = torch.linalg.vector_norm(tangent)
    if float(tangent_norm) < 1e-8:
        raise ValueError('direction parallel to ordinary increment')
    actual_angle = min(angle, math.acos(float(dot)))
    rotated = magnitude * (math.cos(actual_angle) * u + math.sin(actual_angle) * tangent / tangent_norm)
    relative = abs(float(torch.linalg.vector_norm(rotated) / magnitude) - 1)
    if relative > 2e-5:
        raise ValueError('rotated update norm differs')
    return rotated, {'ordinary_cosine_direction': float(dot),
                     'guided_cosine_direction': float(torch.dot(rotated / magnitude, direction)),
                     'ordinary_vs_guided_cosine': float(torch.dot(u, rotated / magnitude)),
                     'rotation_angle_radians': actual_angle,
                     'increment_norm': float(magnitude), 'relative_norm_difference': relative}


def validate_model(model, cfg, plan):
    model.eval()
    result = {}
    with torch.inference_mode():
        for op in cfg['operations']:
            rows = rows_for_plan(cfg, plan, 'validation', op)
            if op != model._guided_operation:
                rows = rows[:cfg['other_operation_eval_answers']]
            values = []
            for row in rows:
                values.append(float(model_loss(model, row)))
                print('GUIDED_EVAL', model._guided_operation, op, len(values), '/', len(rows), flush=True)
            average = sum(values) / len(values)
            result[op] = {'n': len(rows), 'mean_reference_token_nll_per_answer': average,
                          'exp_mean_reference_nll': math.exp(min(average, 30.0)),
                          'per_answer': [{'sample_id': row['sample_id'], 'nll': value}
                                         for row, value in zip(rows, values, strict=True)]}
    return result


def generate_examples(model, cfg, plan, operation):
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    rows = rows_for_plan(cfg, plan, 'validation', operation)[:cfg['generation_answers_per_operation']]
    model.eval()
    out = []
    with torch.inference_mode():
        for row in rows:
            enc = row['tokenized']
            prompt = enc['input_ids'][:enc['prompt_length']]
            inputs = torch.tensor([prompt], device='cuda', dtype=torch.long)
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    max_new_tokens=cfg['generation_max_new_tokens'], do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            text = tokenizer.decode(result[0, len(prompt):], skip_special_tokens=True)
            out.append({'sample_id': row['sample_id'], 'operation': operation, 'prompt': row['prompt'],
                        'reference': row['target'], 'generated': text, 'human_or_expert_reviewed': False})
    return out


def run_arm(cfg, operation, arm):
    if operation not in cfg['operations'] or arm not in cfg['arms']:
        raise ValueError('unknown operation or arm')
    root = ROOT / cfg['output_directory']
    plan = read_json(root / 'plan.json')
    if (plan['status'] != 'prepared' or plan['config_sha256'] != sha(CONFIG) or
            plan['script_sha256'] != sha(Path(__file__)) or plan['directions_sha256'] != sha(root / 'directions.npz') or
            plan['starting_adapter_sha256'] != sha(ROOT / cfg['starting_adapter'] / 'adapter_model.safetensors')):
        raise ValueError('experiment provenance mismatch')
    coords_path = ROOT / cfg['capture_directory'] / 'parameter_coordinates.json'
    if plan['coordinates_sha256'] != sha(coords_path):
        raise ValueError('parameter coordinates changed')
    coords = read_json(coords_path)
    dest = root / 'arms' / operation / arm
    if dest.exists():
        raise FileExistsError('refusing to overwrite ' + str(dest))
    dest.mkdir(parents=True)
    status = dest / 'status.json'
    started = time.monotonic()
    atomic_json(status, {'status': 'initializing', 'operation': operation, 'arm': arm})
    try:
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg['gpu_min_free_gib'] * 1024**3:
            raise RuntimeError('insufficient free GPU memory')
        torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
        torch.set_num_threads(2)
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        random.seed(cfg['seed'])
        logging.set_verbosity_error()
        model, params = model_and_parameters(cfg, coords)
        model._guided_operation = operation
        opt = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        with np.load(root / 'directions.npz', allow_pickle=False) as raw:
            vector_op = cfg['other_function'][operation] if arm == 'other_function_direction' else operation
            direction = torch.from_numpy(raw[vector_op].copy()).to('cuda')
        if not bool(torch.isfinite(direction).all()) or abs(float(torch.linalg.vector_norm(direction)) - 1) > 1e-5:
            raise ValueError('invalid guidance direction')
        if arm == 'matched_random_direction':
            direction = make_random_direction(direction, coords, cfg['seed'] + cfg['operations'].index(operation))
        training = rows_for_plan(cfg, plan, 'training', operation)
        model.train()
        trainable_parameters = torch.cat([p.detach().reshape(-1) for p in params])
        if trainable_parameters.dtype != torch.float32:
            raise ValueError('LoRA trainable parameters must be float32 for matched increment rotation')
        del trainable_parameters
        logs = []
        for epoch in range(cfg['epochs']):
            order = torch.randperm(len(training), generator=torch.Generator().manual_seed(cfg['seed'] + epoch)).tolist()
            for offset in range(0, len(order), cfg['batch_size']):
                if shutil.disk_usage(root).free < cfg['disk_min_remaining_gib'] * 1024**3:
                    raise RuntimeError('disk reserve reached')
                batch = [training[i] for i in order[offset:offset + cfg['batch_size']]]
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for row in batch:
                    loss = model_loss(model, row)
                    loss_sum += float(loss.detach()) / len(batch)
                    (loss / len(batch)).backward()
                clip = float(torch.nn.utils.clip_grad_norm_(params, cfg['gradient_clip_norm'], error_if_nonfinite=True))
                before = flatten(params)
                opt.step()
                ordinary = flatten(params) - before
                metrics = {'increment_norm': float(torch.linalg.vector_norm(ordinary))}
                if arm != 'ordinary_sft':
                    guided, metrics = rotate_increment(ordinary, direction, cfg['rotation_angle_radians'])
                    copy_vector(params, before + guided)
                    actual = flatten(params) - before
                    metrics['actual_norm_relative_error'] = abs(float(torch.linalg.vector_norm(actual)) /
                                                                 metrics['increment_norm'] - 1)
                    if metrics['actual_norm_relative_error'] > 2e-4:
                        raise ValueError('actual written parameter increment norm mismatch')
                    metrics['actual_direction_cosine'] = float(torch.dot(actual, direction) /
                                                                torch.linalg.vector_norm(actual))
                log = {'step': len(logs) + 1, 'epoch': epoch, 'train_loss': loss_sum,
                       'preclip_gradient_norm': clip, **metrics}
                logs.append(log)
                atomic_json(status, {'status': 'training', 'operation': operation, 'arm': arm,
                                     'completed_steps': len(logs), 'total_steps': math.ceil(len(training)/cfg['batch_size'])*cfg['epochs'],
                                     'elapsed_seconds': round(time.monotonic()-started, 2), 'last_step': log})
                print('GUIDED_STEP', operation, arm, json.dumps(log), flush=True)
        model.save_pretrained(dest / 'adapter', safe_serialization=True)
        atomic_json(status, {'status': 'evaluating', 'operation': operation, 'arm': arm, 'completed_steps': len(logs)})
        evaluation = validate_model(model, cfg, plan)
        generations = generate_examples(model, cfg, plan, operation)
        with (dest / 'generations.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for row in generations:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        result = {'status': 'complete', 'operation': operation, 'arm': arm,
                  'guidance_source': None if arm == 'ordinary_sft' else vector_op,
                  'training_answers': len(training), 'training_steps': len(logs), 'train_log': logs,
                  'evaluation': evaluation, 'generation_answers': len(generations),
                  'adapter_sha256': sha(dest / 'adapter/adapter_model.safetensors'),
                  'elapsed_seconds': round(time.monotonic()-started, 2),
                  'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'limitations': cfg['limitations']}
        atomic_json(dest / 'result.json', result)
        atomic_json(status, {'status': 'complete', 'operation': operation, 'arm': arm,
                             'completed_steps': len(logs), 'elapsed_seconds': result['elapsed_seconds']})
        print('GUIDED_ARM_COMPLETE', operation, arm, json.dumps({op: v['mean_reference_token_nll_per_answer']
                                                                 for op, v in evaluation.items()}), flush=True)
    except BaseException as exc:
        atomic_json(status, {'status': 'failed_or_interrupted', 'operation': operation, 'arm': arm,
                             'error': str(exc), 'traceback': traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'arm'])
    parser.add_argument('--operation')
    parser.add_argument('--arm')
    args = parser.parse_args()
    cfg = load_cfg()
    if args.action == 'prepare':
        prepare(cfg)
    else:
        run_arm(cfg, args.operation, args.arm)


if __name__ == '__main__':
    main()
