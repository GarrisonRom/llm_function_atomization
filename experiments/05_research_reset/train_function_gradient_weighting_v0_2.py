#!/usr/bin/env python3
"""Single-seed full SFT comparison using candidate span-gradient sample weights.

Preparation creates a group-disjoint reference subset and freezes a shared train
view. Training writes separate, non-overwriting artifacts per condition. No
final test, RL, parameter projection, or sparse training is used.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/02_adapter_baselines'))
import pilot_train_v0_1 as common
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_function_gradients_v0_1 as diag

CONFIG = ROOT / 'configs/training/function_gradient_weighting_v0_2.json'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    return common.digest(path)


def read(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def groupkeys(rows):
    if any(not isinstance(row.get('group_keys'), list) or not row['group_keys'] for row in rows):
        raise ValueError('each row must have known group keys')
    return {key for row in rows for key in row['group_keys']}


def source_inputs(cfg):
    data = ROOT / cfg['data_directory']
    ann_dir = ROOT / cfg['annotation_directory']
    source = data / 'mixed_candidate_train.jsonl'
    ann_path = ann_dir / 'annotations.jsonl'
    source_manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    annotation_summary = json.loads((ann_dir / 'summary.json').read_text(encoding='utf8'))
    if (source_manifest['sample_sha256'] != sha(source)
            or source_manifest['config_sha256'] != sha(ROOT / cfg['location_config'])
            or annotation_summary['source_sha256'] != sha(source)
            or annotation_summary['annotation_sha256'] != sha(ann_path)
            or annotation_summary['config_sha256'] != sha(ROOT / cfg['source_experiment_config'])):
        raise ValueError('source or annotation provenance mismatch')
    for filename, expected in annotation_summary['tokenizer_file_sha256'].items():
        if sha(ROOT / cfg['model'] / filename) != expected:
            raise ValueError('tokenizer changed: ' + filename)
    rows, annotations = read(source), read(ann_path)
    by_id = {r['sample_id']: r for r in rows}
    ann = {r['sample_id']: r for r in annotations}
    if (len(rows) != 4096 or len(by_id) != len(rows) or len(ann) != len(annotations)
            or set(by_id) != set(ann)):
        raise ValueError('source/annotation IDs do not match')
    dev = []
    for op in OPS:
        path = data / f'{op}_candidate_validation.jsonl'
        if sha(path) != source_manifest['files'][path.name]['sha256']:
            raise ValueError('development source hash mismatch')
        dev.extend(read(path))
    if groupkeys(rows) & groupkeys(dev):
        raise ValueError('known train/development groups overlap')
    return source, ann_path, annotation_summary, rows, ann, dev


def prepare(cfg):
    folder = DEST / 'data'
    if DEST.exists():
        raise FileExistsError(DEST)
    source, ann_path, annotation_summary, rows, ann, dev = source_inputs(cfg)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rng = random.Random(cfg['reference_selection_seed'])
    reference, used = [], set()
    for op, task in diag.CONTRACT:
        candidates = sorted((r for r in rows if r['operation'] == op and r['task_kind'] == task),
                            key=lambda x: x['sample_id'])
        rng.shuffle(candidates)
        selected = []
        for row in candidates:
            keys = set(row['group_keys'])
            roles = ann[row['sample_id']]['token_roles']
            tokens = tok.encode(row['target'], add_special_tokens=False)
            if len(roles) != len(tokens):
                raise ValueError('token-role count mismatch')
            if keys & used or not any(role in diag.FOCUS_ROLES[op] for role in roles):
                continue
            common.tokenized(tok, row, row['target'], cfg['limits'])
            selected.append(row)
            used.update(keys)
            if len(selected) == cfg['reference_per_contract']:
                break
        if len(selected) != cfg['reference_per_contract']:
            raise ValueError('insufficient references for ' + op + '/' + task)
        reference.extend(selected)
    train = [row for row in rows if not set(row['group_keys']) & used]
    removed = [row for row in rows if set(row['group_keys']) & used]
    if groupkeys(train) & groupkeys(reference) or groupkeys(reference) & groupkeys(dev):
        raise ValueError('known group overlap after splitting')
    if len(train) + len(removed) != len(rows):
        raise ValueError('invalid split')
    folder.mkdir(parents=True)
    write_jsonl(folder / 'train.jsonl', train)
    write_jsonl(folder / 'references.jsonl', reference)
    manifest = {
        'status': 'complete', 'config_sha256': sha(CONFIG), 'source_sha256': sha(source),
        'annotation_sha256': sha(ann_path), 'annotation_summary_sha256': sha(ROOT / cfg['annotation_directory'] / 'summary.json'),
        'location_config_sha256': sha(ROOT / cfg['location_config']),
        'tokenizer_file_sha256': annotation_summary['tokenizer_file_sha256'],
        'data_manifest_sha256': sha(ROOT / cfg['data_directory'] / 'manifest.json'),
        'train_sha256': sha(folder / 'train.jsonl'), 'references_sha256': sha(folder / 'references.jsonl'),
        'source_count': len(rows), 'reference_count': len(reference), 'train_count': len(train),
        'excluded_source_count': len(removed), 'excluded_nonreference_count': len(removed) - len(reference),
        'train_by_operation': dict(collections.Counter(r['operation'] for r in train)),
        'train_by_task': dict(collections.Counter(r['operation'] + '/' + r['task_kind'] for r in train)),
        'reference_by_task': dict(collections.Counter(r['operation'] + '/' + r['task_kind'] for r in reference)),
        'known_train_reference_overlap': 0, 'known_train_development_overlap': 0,
        'known_reference_development_overlap': 0, 'candidate_development_count': len(dev),
        'reference_selection_seed': cfg['reference_selection_seed'],
        'limitations': cfg['limitations'],
    }
    (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('FUNCTION_WEIGHT_DATA_READY', json.dumps({k: manifest[k] for k in
          ('source_count', 'train_count', 'reference_count', 'excluded_nonreference_count', 'train_by_task')}), flush=True)


def checked_inputs(cfg):
    folder = DEST / 'data'
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    source, ann_path, _, source_rows, ann, dev = source_inputs(cfg)
    expected = {'config_sha256': sha(CONFIG), 'source_sha256': sha(source),
                'annotation_sha256': sha(ann_path), 'train_sha256': sha(folder / 'train.jsonl'),
                'references_sha256': sha(folder / 'references.jsonl'),
                'location_config_sha256': sha(ROOT / cfg['location_config']),
                'data_manifest_sha256': sha(ROOT / cfg['data_directory'] / 'manifest.json')}
    if manifest['status'] != 'complete' or any(manifest[k] != value for k, value in expected.items()):
        raise ValueError('frozen view changed')
    train, references = read(folder / 'train.jsonl'), read(folder / 'references.jsonl')
    if (len(train) != manifest['train_count'] or len(references) != manifest['reference_count']
            or len({r['sample_id'] for r in train}) != len(train)
            or len({r['sample_id'] for r in references}) != len(references)
            or groupkeys(train) & groupkeys(references) or groupkeys(train) & groupkeys(dev)):
        raise ValueError('frozen split is invalid')
    if not {r['sample_id'] for r in train + references} <= {r['sample_id'] for r in source_rows}:
        raise ValueError('split contains unknown source rows')
    return manifest, train, references, ann


def parameter_hash(names, params):
    h = hashlib.sha256()
    for name, param in zip(names, params, strict=True):
        h.update(name.encode('utf8') + b'\0')
        h.update(param.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def focus_gradient(model, params, encoded, roles, operation):
    prompt = encoded['prompt_len']
    target_n = len(encoded['input_ids']) - prompt - 1  # excludes EOS
    if len(roles) != target_n:
        raise ValueError('token-role count mismatch')
    mask = [role in diag.FOCUS_ROLES[operation] for role in roles]
    if not any(mask):
        return None
    x = torch.tensor([encoded['input_ids']], device='cuda', dtype=torch.long)
    target = torch.tensor(encoded['input_ids'][prompt:prompt + target_n], device='cuda', dtype=torch.long)
    logits = model(input_ids=x, use_cache=False).logits[0, prompt - 1:prompt - 1 + target_n, :].float()
    selected = torch.tensor(mask, device='cuda', dtype=torch.bool)
    loss = F.cross_entropy(logits[selected], target[selected], reduction='mean')
    if not bool(torch.isfinite(loss)):
        raise ValueError('non-finite focus loss')
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    vector = torch.cat([(torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float()).reshape(-1)
                        for g, p in zip(grads, params, strict=True)])
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('non-finite focus gradient')
    return vector


def normalized(vector):
    if vector is None:
        return None
    norm = float(torch.linalg.vector_norm(vector).item())
    return vector / norm if norm > 1e-20 else None


def calculate_weights(model, params, index, rows, encoded, ann, references, reference_encoded,
                      cfg, step, condition):
    grouped = {op: [i for i in index if rows[i]['operation'] == op] for op in OPS}
    weights = {i: 1.0 for i in index}
    details, stats = [], collections.Counter()
    if condition == 'ordinary':
        return weights, details, stats, 0.0
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    prior_mode = model.training
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.eval()
    try:
        for op, indices in grouped.items():
            if len(indices) < 2:
                stats['singleton_groups'] += int(bool(indices))
                continue
            stats['eligible_groups'] += 1
            ref_vectors = []
            ref_ids = []
            tasks = [task for operation, task in diag.CONTRACT if operation == op]
            if len(tasks) != 2 or cfg['reference_per_operation_per_step'] != 2:
                raise ValueError('unexpected reference design')
            for j, task in enumerate(tasks):
                pool = references[(op, task)]
                ref = pool[(step * (1 if j == 0 else 3) + j) % len(pool)]
                rid = ref['sample_id']
                v = focus_gradient(model, params, reference_encoded[rid], ann[rid]['token_roles'], op)
                direction = normalized(v)
                stats['reference_forward_backward'] += 1
                stats['reference_input_tokens'] += len(reference_encoded[rid]['input_ids'])
                ref_ids.append(rid)
                if direction is not None:
                    ref_vectors.append(direction)
                else:
                    stats['reference_zero_or_missing'] += 1
            reference_direction = normalized(torch.stack(ref_vectors).mean(dim=0)) if ref_vectors else None
            raw, cosines = [], []
            for i in indices:
                rid = rows[i]['sample_id']
                v = focus_gradient(model, params, encoded[i], ann[rid]['token_roles'], op)
                direction = normalized(v)
                if v is None:
                    stats['sample_missing_focus'] += 1
                else:
                    stats['sample_forward_backward'] += 1
                    stats['sample_input_tokens'] += len(encoded[i]['input_ids'])
                if reference_direction is None or direction is None:
                    cosine = None
                    stats['sample_neutral_zero_or_missing'] += 1
                else:
                    cosine = max(-1.0, min(1.0, float(torch.dot(direction, reference_direction).item())))
                cosines.append(cosine)
                raw.append(1.0 if cosine is None else 1.0 + cfg['weight_strength'] * cosine)
            # Missing or zero directions must stay neutral even after normalization.
            # Shuffle and normalize only the valid-direction subset, preserving a
            # total operation weight equal to its sample count.
            valid = [j for j, cosine in enumerate(cosines) if cosine is not None]
            assigned = [1.0] * len(indices)
            valid_raw = [raw[j] for j in valid]
            if condition == 'shuffle':
                random.Random(f"{cfg['weight_shuffle_seed']}:{step}:{op}").shuffle(valid_raw)
            for j, value in zip(valid, valid_raw, strict=True):
                assigned[j] = value
            denominator = sum(valid_raw) / len(valid_raw) if valid_raw else 1.0
            if len(valid) < 2:
                stats['groups_fewer_than_two_valid_gradients'] += 1
            for j, (i, cosine, original, value) in enumerate(zip(indices, cosines, raw, assigned, strict=True)):
                weights[i] = value / denominator if cosine is not None else 1.0
                if cosine is None and weights[i] != 1.0:
                    raise ValueError('missing/zero focus gradient was not neutral')
                stats['changed_weight_samples'] += int(abs(weights[i] - 1.0) > 1e-8)
                details.append({'sample_id': rows[i]['sample_id'], 'operation': op, 'cosine': cosine,
                    'raw_alignment_weight': original, 'assigned_raw_weight': value,
                    'normalized_weight': weights[i], 'valid_gradient': cosine is not None,
                    'reference_sample_ids': ref_ids})
            if not math.isclose(sum(weights[i] for i in indices), len(indices), abs_tol=1e-8):
                raise ValueError('within-operation normalization failed')
    finally:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        model.train(prior_mode)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
    return weights, details, stats, elapsed


def train(cfg, condition, seed):
    if condition not in cfg['conditions'] or seed not in cfg['seeds']:
        raise ValueError('unknown condition or seed')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    name = f'{condition}_seed{seed}'
    dest = DEST / 'adapters' / name
    if dest.exists():
        raise FileExistsError(dest)
    manifest, rows, ref_rows, ann = checked_inputs(cfg)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    encoded = [common.tokenized(tok, row, row['target'], cfg['limits']) for row in rows]
    reference_encoded = {r['sample_id']: common.tokenized(tok, r, r['target'], cfg['limits']) for r in ref_rows}
    for row, item in zip(rows, encoded, strict=True):
        roles = ann[row['sample_id']]['token_roles']
        if len(roles) != len(item['input_ids']) - item['prompt_len'] - 1:
            raise ValueError('training token-role alignment mismatch')
    references = collections.defaultdict(list)
    for row in ref_rows:
        references[(row['operation'], row['task_kind'])].append(row)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'],
        lora_dropout=cfg['lora_dropout'], target_modules=cfg['target_modules'], bias='none', task_type=TaskType.CAUSAL_LM))
    model.train()
    names, params = zip(*[(name, p) for name, p in model.named_parameters() if p.requires_grad])
    if not params or any('.q_proj.' not in name and '.v_proj.' not in name for name in names):
        raise ValueError('unexpected trainable parameters')
    initial_sha = parameter_hash(names, params)
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    micro = cfg['micro_batch_size']
    effective = micro * cfg['gradient_accumulation_steps']
    if effective != 8:
        raise ValueError('unexpected effective batch size')
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    order_hash = hashlib.sha256()
    stats = collections.Counter()
    step = seen = input_tokens = target_tokens = clipped = 0
    diagnostic_seconds = 0.0
    with (dest / 'train_log.jsonl').open('x', encoding='utf8', newline='\n') as log:
        for epoch in range(cfg['train_epochs']):
            order = list(range(len(rows)))
            random.Random(seed + epoch).shuffle(order)
            order = [i for j in range(0, len(order), 128)
                     for i in sorted(order[j:j + 128], key=lambda k: len(encoded[k]['input_ids']))]
            for offset in range(0, len(order), effective):
                index = order[offset:offset + effective]
                optimizer.zero_grad(set_to_none=True)
                weights, details, diagnostics, seconds = calculate_weights(model, params, index, rows, encoded,
                    ann, references, reference_encoded, cfg, step, condition)
                diagnostic_seconds += seconds
                stats.update(diagnostics)
                if not all(math.isfinite(weights[i]) and weights[i] > 0 for i in index):
                    raise ValueError('invalid sample weight')
                nll_sum = loss_sum = 0.0
                for i in index:
                    order_hash.update((rows[i]['sample_id'] + '\n').encode('utf8'))
                for j in range(0, len(index), micro):
                    part = index[j:j + micro]
                    batch = common.batch_pad([encoded[i] for i in part], tok.pad_token_id, 'cuda')
                    output = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False)
                    shifted = batch['labels'][:, 1:]
                    mask = shifted.ne(-100)
                    selected = output.logits[:, :-1, :][mask].float()
                    token_losses = F.cross_entropy(selected, shifted[mask], reduction='none')
                    item_ids = torch.arange(len(part), device='cuda').unsqueeze(1).expand_as(shifted)[mask]
                    item_sums = torch.zeros(len(part), device='cuda', dtype=token_losses.dtype).scatter_add(0, item_ids, token_losses)
                    counts = mask.sum(dim=1)
                    if bool((counts <= 0).any()):
                        raise ValueError('empty response')
                    sample_losses = item_sums / counts
                    factors = torch.tensor([weights[i] for i in part], device='cuda', dtype=sample_losses.dtype)
                    loss = (sample_losses * factors).sum() / len(index)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError('non-finite SFT loss')
                    loss.backward()
                    nll_sum += float(sample_losses.detach().sum().item())
                    loss_sum += float(loss.detach().item())
                    seen += len(part)
                    input_tokens += int(batch['attention_mask'].sum())
                    target_tokens += int(mask.sum())
                    del output, selected, token_losses, batch
                norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip_threshold'], error_if_nonfinite=True).item())
                clipped += int(norm > cfg['clip_threshold'])
                optimizer.step()
                step += 1
                record = {'epoch': epoch + 1, 'step': step, 'examples_seen': seen, 'examples_in_step': len(index),
                          'sample_mean_nll': nll_sum / len(index), 'weighted_sample_mean_nll': loss_sum,
                          'preclip_grad_norm': norm, 'diagnostic_seconds': seconds,
                          'diagnostic_counts': dict(diagnostics), 'weights': details,
                          'elapsed_seconds': time.perf_counter() - start}
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
                log.flush()
                if step == 1 or step % 128 == 0:
                    print('FUNCTION_WEIGHT_TRAIN', name, json.dumps({k: record[k] for k in
                        ('step', 'sample_mean_nll', 'weighted_sample_mean_nll', 'preclip_grad_norm', 'elapsed_seconds')}), flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    model.save_pretrained(dest / 'adapter', safe_serialization=True)
    result = {'status': 'complete', 'condition': name, 'intervention': condition, 'seed': seed,
        'config_sha256': sha(ROOT / cfg['location_config']), 'intervention_config_sha256': sha(CONFIG),
        'training_script_sha256': sha(Path(__file__)), 'data_sha256': manifest['train_sha256'],
        'data_manifest_sha256': sha(DEST / 'data/manifest.json'), 'source_data_sha256': manifest['source_sha256'],
        'annotation_sha256': manifest['annotation_sha256'], 'reference_sha256': manifest['references_sha256'],
        'initial_trainable_parameters_sha256': initial_sha, 'training_order_sha256': order_hash.hexdigest(),
        'train_samples': len(rows), 'reference_samples': len(ref_rows), 'examples_seen': seen,
        'optimizer_steps': step, 'epochs': cfg['train_epochs'], 'clipped_steps': clipped,
        'trainable_parameters': sum(p.numel() for p in params), 'optimizer': 'AdamW',
        'processed_nonpadding_tokens': input_tokens, 'response_target_tokens_including_eos': target_tokens,
        'training_seconds_excluding_load_and_save': duration, 'diagnostic_wall_seconds': diagnostic_seconds,
        'diagnostic_counts': dict(stats), 'max_allocated_gpu_gib': torch.cuda.max_memory_allocated() / 1024**3,
        'max_reserved_gpu_gib': torch.cuda.max_memory_reserved() / 1024**3, 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
        'dtype': 'bfloat16', 'limitations': cfg['limitations']}
    (dest / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('FUNCTION_WEIGHT_TRAIN_COMPLETE', name, json.dumps({k: result[k] for k in
          ('optimizer_steps', 'training_seconds_excluding_load_and_save', 'diagnostic_wall_seconds',
           'initial_trainable_parameters_sha256', 'training_order_sha256')}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=('prepare', 'train'), required=True)
    parser.add_argument('--condition')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.action == 'prepare':
        prepare(cfg)
    else:
        train(cfg, args.condition, args.seed)


if __name__ == '__main__':
    main()
