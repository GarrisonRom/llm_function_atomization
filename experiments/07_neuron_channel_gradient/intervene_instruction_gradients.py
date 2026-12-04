#!/usr/bin/env python3
"""Swap only instruction wording on the same inputs and measure LoRA gradients."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_instruction_counterfactual_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else None


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = json.loads((ROOT / cfg['base_experiment_config']).read_text(encoding='utf8'))
    obs = json.loads((ROOT / cfg['observation_config']).read_text(encoding='utf8'))
    run = ROOT / base['run_directory']
    audit_path = run / 'instruction_cluster_audit/summary.json'
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    if audit['status'] != 'complete_exploratory_posthoc':
        raise ValueError('missing post-hoc instruction audit')
    wanted = set(audit['development_sample_ids'])
    data_path = ROOT / base['data_directory'] / 'development_both_views.jsonl.gz'
    if sha(data_path) != audit['source_sha256']['candidate_validation']:
        raise ValueError('development source changed')
    rows = []
    with gzip.open(data_path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in wanted:
                rows.append(row)
    if len(rows) != cfg['expected_development_samples'] or {r['sample_id'] for r in rows} != wanted:
        raise ValueError('counterfactual sample coverage mismatch')
    rows.sort(key=lambda r: r['sample_id'])
    cluster_dir = ROOT / base['cluster_directory']
    assignment_path = cluster_dir / 'assignments_k4.jsonl'
    if sha(assignment_path) != audit['assignments_sha256']:
        raise ValueError('cluster assignments changed')
    assignments = {}
    with assignment_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in wanted:
                assignments[row['sample_id']] = row['cluster']
    centers = np.load(cluster_dir / 'centers_k4.npy', allow_pickle=False).astype(np.float64)
    if centers.shape != (4, obs['global_sketch_dimensions']):
        raise ValueError('unexpected cluster center shape')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory for the shared probe')
    if cfg['gpu_max_memory_fraction'] > .3:
        raise ValueError('probe GPU memory fraction exceeds limit')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(1)
    dest = ROOT / cfg['output_directory']
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    hooks = []
    try:
        model_dir = ROOT / base['model']
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        adapter = ROOT / base['initial_adapter']
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True).eval()
        layers = model.get_base_model().model.layers
        gates = [torch.ones(6144, dtype=torch.float32, device='cuda') for _ in layers]
        for layer, gate in zip(layers, gates, strict=True):
            def apply_gate(module, args, selected_gate=gate):
                return (args[0] * selected_gate.to(dtype=args[0].dtype), *args[1:])
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(apply_gate))
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        saved_coordinates = json.loads((ROOT / obs['output_directory'] / 'parameter_coordinates_base_initial_lora.json').read_text(encoding='utf8'))
        if [(name, list(p.shape)) for name, p in named] != [(x['name'], x['shape']) for x in saved_coordinates]:
            raise ValueError('trainable parameter coordinates changed')
        size = sum(p.numel() for p in params)
        gen = torch.Generator(device='cpu').manual_seed(obs['sketch_seed'])
        dimension = obs['global_sketch_dimensions']
        bucket = torch.randint(dimension, (size,), generator=gen, dtype=torch.long).to('cuda')
        _ = torch.randint(obs['layer_sketch_dimensions'], (size,), generator=gen, dtype=torch.long)
        signs = torch.randint(2, (size,), generator=gen, dtype=torch.int8).float().mul_(2).sub_(1).to('cuda')

        def gradient(prompt_ids, target_ids):
            ids = torch.tensor([list(prompt_ids) + target_ids], dtype=torch.long, device='cuda')
            labels = torch.tensor(target_ids, dtype=torch.long, device='cuda')
            outputs = model(input_ids=ids, use_cache=False)
            logits = outputs.logits[0, len(prompt_ids)-1:len(prompt_ids)-1+len(target_ids), :].float()
            loss = F.cross_entropy(logits, labels, reduction='mean')
            grads = torch.autograd.grad(loss, tuple(params), allow_unused=True)
            flat = torch.cat([torch.zeros(p.numel(), dtype=torch.float32, device='cuda') if g is None
                              else g.detach().float().reshape(-1) for g, p in zip(grads, params, strict=True)])
            if not bool(torch.isfinite(flat).all()):
                raise ValueError('nonfinite gradient')
            sketch = torch.zeros(dimension, dtype=torch.float32, device='cuda')
            sketch.scatter_add_(0, bucket, flat * signs)
            result = (float(loss.detach()), flat.cpu().numpy(), sketch.cpu().numpy())
            del ids, labels, outputs, logits, loss, grads, flat, sketch
            return result

        shard_dir = ROOT / obs['output_directory'] / 'shards/base_initial_lora'
        records, sketches_before, sketches_after = [], [], []
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as stream:
            for idx, row in enumerate(rows, 1):
                spans = [s for s in row['input_spans'] if s['role'] == 'task_instruction']
                if len(spans) != 1 or spans[0]['field'] != 'prompt':
                    raise ValueError('bad instruction span')
                span = spans[0]
                old_variant = str(row['instruction_variant'])
                new_variant = '1' if old_variant == '0' else '0'
                old = audit['instruction_templates'][old_variant]
                new = audit['instruction_templates'][new_variant]
                prompt = row['prompt']
                if prompt[span['start']:span['end']] != old:
                    raise ValueError('unexpected original instruction')
                changed = prompt[:span['start']] + new + prompt[span['end']:]
                prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                                        add_generation_prompt=True, enable_thinking=False)
                alternate = tokenizer.apply_chat_template([{'role': 'user', 'content': changed}], tokenize=True,
                                                           add_generation_prompt=True, enable_thinking=False)
                enc = row['tokenized']
                if list(prefix) != enc['input_ids'][:enc['prompt_length']]:
                    raise ValueError('original prompt tokenization changed')
                target_ids = enc['input_ids'][enc['prompt_length']:]
                before_loss, before, sb = gradient(prefix, target_ids)
                after_loss, after, sa = gradient(alternate, target_ids)
                nb, na = float(np.linalg.norm(sb)), float(np.linalg.norm(sa))
                if nb <= 0 or na <= 0:
                    raise ValueError('zero sketch')
                old_cluster = int(np.argmax(centers @ (sb / nb)))
                new_cluster = int(np.argmax(centers @ (sa / na)))
                shard_name = sha256((row['split'] + '|' + row['pair_id']).encode('utf8')).hexdigest() + '.npz'
                with np.load(shard_dir / shard_name, allow_pickle=False) as saved:
                    metadata = json.loads(saved['metadata'].tobytes().decode('utf8'))
                    indices = [j for j, item in enumerate(metadata) if item['sample_id'] == row['sample_id']]
                    if len(indices) != 1:
                        raise ValueError('missing original sketch')
                    original_sketch = saved['whole_global_sketch'][indices[0]].copy()
                record = {'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'old_instruction_variant': old_variant,
                          'new_instruction_variant': new_variant, 'reference_tokens': len(target_ids),
                          'old_cluster': old_cluster, 'new_cluster': new_cluster,
                          'saved_cluster': assignments[row['sample_id']],
                          'recomputed_vs_saved_sketch_cosine': cosine(sb, original_sketch),
                          'exact_gradient_cosine_old_vs_new': cosine(before, after),
                          'old_gradient_norm': float(np.linalg.norm(before)), 'new_gradient_norm': float(np.linalg.norm(after)),
                          'old_reference_loss': before_loss, 'new_reference_loss': after_loss}
                stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n'); stream.flush()
                records.append(record); sketches_before.append(sb); sketches_after.append(sa)
                if idx % 10 == 0:
                    print('INSTRUCTION_INTERVENTION_PROGRESS', idx, '/', len(rows),
                          'seconds', round(time.monotonic() - started, 2), flush=True)
        with (dest / 'sketches.npz').open('xb') as stream:
            np.savez_compressed(stream, original=np.stack(sketches_before), rewritten=np.stack(sketches_after))
        recomputed = [r['recomputed_vs_saved_sketch_cosine'] for r in records]
        if any(v is None for v in recomputed):
            raise ValueError('zero recomputed or saved gradient sketch')
        match = sum(r['old_cluster'] == r['saved_cluster'] for r in records)
        flip = sum(r['old_cluster'] != r['new_cluster'] for r in records)
        valid = min(recomputed) >= .98 and match >= 95
        report = {'status': 'complete_exploratory' if valid else 'complete_recomputation_mismatch',
                  'samples': len(records), 'original_cluster_matches_saved': match,
                  'original_recomputation_sketch_cosine_min_median': [min(recomputed), float(np.median(recomputed))],
                  'cluster_assignment_changed_after_instruction_swap': flip,
                  'exact_gradient_cosine_old_vs_new_p10_median_p90': [float(x) for x in np.quantile(
                      [r['exact_gradient_cosine_old_vs_new'] for r in records], [.1, .5, .9])],
                  'transitions': {f'{a}->{b}': sum(r['old_cluster'] == a and r['new_cluster'] == b for r in records)
                                  for a in range(4) for b in range(4)},
                  'config_sha256': sha(CONFIG), 'audit_sha256': sha(audit_path),
                  'script_sha256': sha(Path(__file__)), 'data_sha256': sha(data_path),
                  'initial_adapter_sha256': sha(adapter / 'adapter_model.safetensors'),
                  'cluster_centers_sha256': sha(cluster_dir / 'centers_k4.npy'),
                  'per_sample_sha256': sha(dest / 'per_sample.jsonl'), 'sketches_sha256': sha(dest / 'sketches.npz'),
                  'gpu': torch.cuda.get_device_name(0), 'gpu_free_gib_at_start': round(free / 1024**3, 3),
                  'gpu_total_gib': round(total / 1024**3, 3),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'limitations': ['Post-hoc stratum and templates were chosen after inspecting gradient-cluster associations.',
                      'Only one task family, one model state, and two familiar instruction variants are intervened.',
                      'The same reference is used under each wording; equivalence of the two instructions still needs independent review.',
                      'Cluster center assignments use CountSketch; exact full-gradient cosine is computed directly.',
                      'An induced gradient change does not establish a change in generation quality or micro-fine-tuning benefit.',
                      'Probe shares the GPU with training and may affect elapsed time, subject to per-process memory limits.']}
        (dest / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('INSTRUCTION_INTERVENTION_COMPLETE', json.dumps({k: report[k] for k in
              ('status', 'samples', 'original_cluster_matches_saved', 'cluster_assignment_changed_after_instruction_swap',
               'exact_gradient_cosine_old_vs_new_p10_median_p90')}), flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()},
            ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == '__main__':
    main()
