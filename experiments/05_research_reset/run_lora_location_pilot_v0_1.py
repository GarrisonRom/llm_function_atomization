#!/usr/bin/env python3
"""Run one ordinary-SFT LoRA placement condition or its development evaluation."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/02_adapter_baselines'))
sys.path.insert(0, str(ROOT / 'experiments/03_scale_up'))
sys.path.insert(0, str(ROOT / 'experiments/05_research_reset'))
import pilot_train_v0_1 as common
import eval_scale_v0_1 as old_eval
import reassess_development_v0_1 as reassess

CONFIG = ROOT / 'configs/training/lora_location_pilot_v0_1.json'
LOCATION = ROOT / 'outputs/experiments/research_reset_v0_1/lora_location_pilot'
DATA = LOCATION / 'data'
SOURCE = ROOT / 'outputs/experiments/scale_four_operations_v0_1/data'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    return common.digest(path)


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def checked_data(cfg):
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf8'))
    data = DATA / 'mixed_candidate_train.jsonl'
    if manifest['config_sha256'] != sha(CONFIG) or manifest['sample_sha256'] != sha(data):
        raise ValueError('frozen data or configuration changed')
    return manifest, read(data)


def tokenizer(cfg, left=False):
    result = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                                            padding_side='left' if left else 'right')
    if result.pad_token_id is None:
        result.pad_token = result.eos_token
    return result


def train(cfg, name):
    data_manifest, rows = checked_data(cfg)
    destination = LOCATION / 'adapters' / name
    if destination.exists():
        raise FileExistsError(destination)
    seed = cfg['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok = tokenizer(cfg)
    encoded = [common.tokenized(tok, r, r['target'], cfg) for r in rows]
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    condition = cfg['conditions'][name]
    matches = collections.Counter(n.rsplit('.', 1)[-1] for n, module in model.named_modules()
                                   if n.rsplit('.', 1)[-1] in condition['target_modules'])
    if any(matches[t] != model.config.num_hidden_layers for t in condition['target_modules']):
        raise ValueError('unexpected matched target counts ' + str(matches))
    model = get_peft_model(model, LoraConfig(r=condition['rank'], lora_alpha=condition['alpha'],
        lora_dropout=cfg['lora_dropout'], target_modules=condition['target_modules'], bias='none', task_type=TaskType.CAUSAL_LM))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    destination.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    step = seen = input_tokens = target_tokens = 0
    order_digest = hashlib.sha256()
    losses = []
    with (destination / 'train_log.jsonl').open('x', encoding='utf8', newline='\n') as log:
        for epoch in range(cfg['train_epochs']):
            order = list(range(len(encoded)))
            random.Random(seed + epoch).shuffle(order)
            window = cfg['micro_batch_size'] * 32
            order = [i for j in range(0, len(order), window)
                     for i in sorted(order[j:j + window], key=lambda k: len(encoded[k]['input_ids']))]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(order), cfg['micro_batch_size']):
                indices = order[offset:offset + cfg['micro_batch_size']]
                batch = common.batch_pad([encoded[i] for i in indices], tok.pad_token_id, 'cuda')
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError(f'non-finite loss at epoch {epoch} offset {offset}')
                (loss / cfg['gradient_accumulation_steps']).backward()
                seen += len(indices)
                input_tokens += int(batch['attention_mask'].sum())
                target_tokens += int((batch['labels'] != -100).sum())
                for i in indices:
                    order_digest.update((rows[i]['sample_id'] + '\n').encode('utf8'))
                losses.append(float(loss.detach().cpu()))
                batch_num = offset // cfg['micro_batch_size'] + 1
                if batch_num % cfg['gradient_accumulation_steps'] == 0 or offset + cfg['micro_batch_size'] >= len(order):
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm']).detach().cpu())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    rec = {'epoch': epoch + 1, 'step': step, 'examples_seen': seen, 'loss': losses[-1],
                           'preclip_grad_norm': grad_norm, 'elapsed_seconds': round(time.perf_counter() - started, 3)}
                    log.write(json.dumps(rec) + '\n')
                    log.flush()
                    if step == 1 or step % 128 == 0:
                        print('LOCATION_TRAIN', name, json.dumps(rec), flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter() - started
    model.save_pretrained(destination / 'adapter', safe_serialization=True)
    adapter_bytes = sum(p.stat().st_size for p in (destination / 'adapter').rglob('*') if p.is_file())
    source_info = ROOT / cfg['model'] / 'SOURCE.json'
    result = {'status': 'complete', 'condition': name, 'method': 'ordinary_lora_sft',
              'seed': seed, 'samples': len(rows), 'examples_seen': seen, 'epochs': cfg['train_epochs'],
              'optimizer_steps': step, 'processed_nonpadding_tokens': input_tokens, 'response_target_tokens': target_tokens,
              'training_order_sha256': order_digest.hexdigest(), 'data_sha256': data_manifest['sample_sha256'],
              'data_manifest_sha256': sha(DATA / 'manifest.json'), 'config_sha256': sha(CONFIG),
              'script_sha256': sha(Path(__file__)), 'base_source_sha256': sha(source_info) if source_info.exists() else None,
              'target_modules': condition['target_modules'], 'target_module_counts': dict(matches),
              'rank': condition['rank'], 'alpha': condition['alpha'], 'alpha_over_r': condition['alpha'] / condition['rank'],
              'trainable_parameters': trainable, 'adapter_bytes': adapter_bytes,
              'optimizer': 'AdamW', 'learning_rate': cfg['learning_rate'], 'weight_decay': cfg['weight_decay'],
              'max_grad_norm': cfg['max_grad_norm'], 'mean_microbatch_loss': sum(losses) / len(losses),
              'training_seconds_excluding_model_loading_and_save': duration,
              'max_allocated_gpu_gib': torch.cuda.max_memory_allocated() / 1024**3,
              'max_reserved_gpu_gib': torch.cuda.max_memory_reserved() / 1024**3,
              'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'transformers': transformers.__version__, 'peft': peft.__version__, 'dtype': 'bfloat16',
              'limitations': cfg['limitations']}
    (destination / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('LOCATION_TRAIN_COMPLETE', name, json.dumps({k: result[k] for k in ('trainable_parameters', 'training_seconds_excluding_model_loading_and_save', 'max_allocated_gpu_gib', 'training_order_sha256')}), flush=True)


def evaluate(cfg, name):
    checked_data(cfg)
    adapter = LOCATION / 'adapters' / name
    training = json.loads((adapter / 'result.json').read_text(encoding='utf8'))
    if training['status'] != 'complete' or training['config_sha256'] != sha(CONFIG):
        raise ValueError('incomplete or changed training')
    source_manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    op_rows = {}
    for op in OPS:
        path = SOURCE / f'{op}_candidate_validation.jsonl'
        if sha(path) != source_manifest['files'][path.name]['sha256']:
            raise ValueError('validation hash mismatch ' + str(path))
        if (LOCATION / 'evaluation' / op / name).exists():
            raise FileExistsError('evaluation exists for ' + op)
        op_rows[op] = read(path)
    tok = tokenizer(cfg, left=True)
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    model = PeftModel.from_pretrained(base, adapter / 'adapter', is_trainable=False).eval()
    old_eval.OUTPUT, old_eval.CONFIG = LOCATION, CONFIG
    for op in OPS:
        old_eval.evaluate_condition(model, tok, op_rows[op], cfg, op, name)
    groups = {}
    for op, rows in op_rows.items():
        pred_path = LOCATION / 'evaluation' / op / name / 'predictions.jsonl'
        preds = read(pred_path)
        by_id = {r['sample_id']: r for r in rows}
        if len(preds) != len(by_id) or {p['sample_id'] for p in preds} != set(by_id):
            raise ValueError('mismatched prediction IDs ' + op)
        counts = collections.Counter()
        by_task = collections.defaultdict(collections.Counter)
        for pred in preds:
            rec, items = reassess.assess(by_id[pred['sample_id']], pred)
            for c in (counts, by_task[rec['task_kind']]):
                c['responses'] += 1
                for key in ('format', 'conclusion', 'evidence', 'reason_text', 'reason_code'):
                    if key in rec:
                        c[key + '/' + str(rec[key])] += 1
                c['old_proxy_success'] += int(bool(rec['old_proxy_success']))
                for item in items:
                    c['items'] += 1
                    for key in ('conclusion', 'evidence', 'reason_text'):
                        c['item_' + key + '/' + str(item[key])] += 1
        metrics_path = LOCATION / 'evaluation' / op / name / 'metrics.json'
        metrics = json.loads(metrics_path.read_text(encoding='utf8'))
        groups[op] = {'overall': dict(counts), 'tasks': {k: dict(v) for k, v in sorted(by_task.items())},
                      'prediction_sha256': sha(pred_path), 'metrics_sha256': sha(metrics_path),
                      'generation_cost': {k: metrics.get(k) for k in ('n', 'model_generations', 'input_tokens', 'output_tokens', 'wall_seconds_batched', 'generation_limit_count')}}
    folder = LOCATION / 'summaries'
    folder.mkdir(parents=True, exist_ok=True)
    summary = {'status': 'complete', 'condition': name, 'split': 'candidate_validation', 'groups': groups,
               'reassessment_scorer_sha256': sha(Path(reassess.__file__)), 'training_result_sha256': sha(adapter / 'result.json'),
               'limitations': cfg['limitations'] + ['Natural language reasons are not semantically scored.', 'Python uses a restricted AST evaluator and finite tests.']}
    with (folder / f'{name}.json').open('x', encoding='utf8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('LOCATION_EVALUATION_COMPLETE', name, json.dumps({op: groups[op]['overall'] for op in OPS}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=('train', 'evaluate'), required=True)
    parser.add_argument('--condition', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.condition not in cfg['conditions']:
        raise ValueError('unknown condition')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    (train if args.action == 'train' else evaluate)(cfg, args.condition)


if __name__ == '__main__':
    main()
