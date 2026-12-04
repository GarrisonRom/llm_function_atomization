#!/usr/bin/env python3
"""Observe sampled output windows and their position/layer/parameter signals.

Self-generated text is analyzed under its own next-token likelihood and is not
automatically a correct reasoning demonstration or supervised training target.
Only candidate_train groups are read. No parameters are updated.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, logging

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/07_neuron_channel_gradient'))
from observe import save_npz, sha, write_json

CONFIG = ROOT / 'configs/training/functional_trajectory_v0_2.json'


def position_windows(prompt, length, width):
    windows = []
    # Context positions are indexed independently from target loss positions.
    for side, begin, end in (('prompt', 0, prompt), ('generated_context', prompt, length)):
        for start in range(begin, end, width):
            windows.append({'side': side, 'start': start, 'end': min(end, start + width)})
    return windows


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source_cfg_path = ROOT / cfg['source_config']
    source_cfg = json.loads(source_cfg_path.read_text(encoding='utf8'))
    checkpoint = next(c for c in source_cfg['checkpoints'] if c['name'] == cfg['checkpoint'])
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .4:
        raise RuntimeError('GPU unavailable or memory fraction exceeds 0.4')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    logging.set_verbosity_error()
    destination = ROOT / cfg['output_directory'] / 'observation'
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    started = time.monotonic()
    try:
        generation = ROOT / cfg['output_directory'] / 'generation'
        expected_views = cfg['groups_per_family'] * len(cfg['families']) * 4
        progress = {'processed': 0, 'skipped_incomplete': 0}
        def complete_views():
            # Files are written atomically. Wait for each generation while the
            # independent generation process is active; never read partial JSON.
            for i in range(expected_views):
                filename = f'view_{i:04d}.json'
                path = generation / filename
                while not path.exists():
                    status_path = generation / 'status.json'
                    if status_path.exists():
                        status = json.loads(status_path.read_text(encoding='utf8')).get('status')
                        if status in ('failed_or_interrupted', 'complete_generation'):
                            raise RuntimeError('generation stopped before ' + filename + ': ' + status)
                    time.sleep(2)
                row = json.loads(path.read_text(encoding='utf8'))
                if row['split'] != 'candidate_train':
                    raise ValueError('unexpected generation split')
                progress['processed'] += 1
                if not (row['eos_reached'] and row['reasoning_close_tag_present']):
                    progress['skipped_incomplete'] += 1
                    continue
                row['generation_path'] = filename
                row['generation_sha256'] = sha(path)
                yield (None, row['split'], row['task_family'], row['pair_id'], [row])
        selected = complete_views()
        base = AutoModelForCausalLM.from_pretrained(ROOT / source_cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model = PeftModel.from_pretrained(base, ROOT / checkpoint['adapter'], is_trainable=False).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        layers = model.get_base_model().model.layers
        n_layers, channels = len(layers), int(model.config.intermediate_size)
        heads, hidden = int(model.config.num_attention_heads), int(model.config.hidden_size)
        generator = torch.Generator(device='cpu').manual_seed(cfg['projection_seed'])
        signs = torch.randint(0, 2, (cfg['projected_weight_rows'], hidden), generator=generator,
                              dtype=torch.int8).to(device='cuda', dtype=torch.float32)
        signs = signs.mul_(2).sub_(1).div_(math.sqrt(cfg['projected_weight_rows']))
        capture, active, handles = {}, {'capture': False}, []
        for li, layer in enumerate(layers):
            def mlp_pre(module, args, index=li):
                if active['capture']:
                    capture[('mlp_input', index)] = args[0]
                return args
            def mlp_post(module, args, output, index=li):
                if active['capture']:
                    capture[('mlp_output', index)] = output
                return output
            def head_pre(module, args, index=li):
                if active['capture']:
                    capture[('heads_input', index)] = args[0]
                return args
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(mlp_pre))
            handles.append(layer.mlp.down_proj.register_forward_hook(mlp_post))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_pre))
        counts = Counter()
        completed = 0
        seen_groups = set()
        for _, split, family, pair_id, rows in selected:
            for row in rows:
                prompt_ids = row['prompt_ids']
                generated = row['generated_ids']
                if not generated:
                    raise ValueError('empty output')
                ids = prompt_ids + generated
                output_text = row['raw_generated_text']
                eos_reached = row['eos_reached']
                closed_reasoning = row['reasoning_close_tag_present']
                context = position_windows(len(prompt_ids), len(ids), cfg['context_window_tokens'])
                target_windows = [(a, min(len(generated), a + cfg['target_window_tokens']))
                                  for a in range(0, len(generated), cfg['target_window_tokens'])]
                view_path = destination / f'view_{completed:04d}'
                view_path.mkdir()
                meta = {'sample_id': row['sample_id'], 'pair_id': pair_id, 'split': split,
                        'task_family': family, 'operation': row['operation'], 'language': row['language'],
                        'source_dataset': row['source_dataset'], 'material_sha256': row['material_sha256'],
                        'group_keys': row['group_keys'], 'prompt_tokens': len(prompt_ids),
                        'generated_tokens': len(generated), 'eos_reached': eos_reached,
                        'reached_max_new_tokens': row['reached_max_new_tokens'],
                        'reasoning_close_tag_present': closed_reasoning, 'input_ids': ids,
                        'generation_path': row['generation_path'], 'generation_sha256': row['generation_sha256'],
                        'final_contract_metrics': row['final_contract_metrics'],
                        'generated_text_with_special_tokens': output_text, 'context_windows': context,
                        'target_windows': [{'index': i, 'start_in_generated': a, 'end_in_generated': b}
                                           for i, (a, b) in enumerate(target_windows)],
                        'status': 'collecting'}
                write_json(view_path / 'metadata.json', meta)
                capture.clear()
                active['capture'] = True
                model.config.use_cache = False
                full = torch.tensor([ids], dtype=torch.long, device='cuda')
                embed = model.get_input_embeddings()(full).detach().requires_grad_(True)
                output = model(inputs_embeds=embed, use_cache=False)
                target_ids = torch.tensor(generated, dtype=torch.long, device='cuda')
                logits = output.logits[0, len(prompt_ids)-1:len(prompt_ids)-1+len(generated), :].float()
                losses = F.cross_entropy(logits, target_ids, reduction='none')
                if not bool(torch.isfinite(losses).all()):
                    raise ValueError('nonfinite self-likelihood')
                keys = [(name, li) for name in ('mlp_input', 'mlp_output', 'heads_input') for li in range(n_layers)]
                tensors = [capture[key] for key in keys]
                # Forward statistics are recorded separately from gradients.
                mlp_mean = np.zeros((len(context), n_layers, channels), dtype=np.float32)
                mlp_rms = np.zeros((len(context), n_layers, channels), dtype=np.float32)
                head_rms = np.zeros((len(context), n_layers, heads), dtype=np.float32)
                with torch.no_grad():
                    for li in range(n_layers):
                        mlp_x = tensors[li][0]
                        head_x = tensors[2*n_layers+li][0]
                        for ci, window in enumerate(context):
                            a, b = window['start'], window['end']
                            x = mlp_x[a:b].float()
                            h = head_x[a:b].float().reshape(b-a, heads, -1)
                            mlp_mean[ci, li] = x.mean(dim=0).cpu().numpy()
                            mlp_rms[ci, li] = x.square().mean(dim=0).sqrt().cpu().numpy()
                            head_rms[ci, li] = h.square().mean(dim=(0, 2)).sqrt().cpu().numpy()
                save_npz(view_path / 'forward_activations.npz', mlp_activation_mean=mlp_mean,
                         mlp_activation_rms=mlp_rms, attention_head_output_rms=head_rms)
                del mlp_mean, mlp_rms, head_rms
                for wi, (start, end) in enumerate(target_windows):
                    loss = losses[start:end].mean()
                    values = torch.autograd.grad(loss, tensors, retain_graph=(wi + 1 < len(target_windows)))
                    mlp_gate = np.zeros((len(context), n_layers, channels), dtype=np.float32)
                    head_gate = np.zeros((len(context), n_layers, heads), dtype=np.float32)
                    weight_sketch = np.zeros((n_layers, cfg['projected_weight_rows'], channels), dtype=np.float32)
                    for li in range(n_layers):
                        mlp_x = tensors[li][0]
                        mlp_grad = values[li][0]
                        delta = values[n_layers+li][0]
                        head_x = tensors[2*n_layers+li][0]
                        head_grad = values[2*n_layers+li][0]
                        for ci, window in enumerate(context):
                            a, b = window['start'], window['end']
                            score = (mlp_x[a:b].float() * mlp_grad[a:b].float()).sum(dim=0)
                            mlp_gate[ci, li] = score.detach().cpu().numpy()
                            hscore = (head_x[a:b].float() * head_grad[a:b].float()).reshape(b-a, heads, -1)
                            head_gate[ci, li] = hscore.sum(dim=(0, 2)).detach().cpu().numpy()
                        # Exact weight-gradient projected on its output dimension:
                        # R @ (delta.T @ mlp_x) = (delta @ R.T).T @ mlp_x.
                        projected = (delta.float() @ signs.T).T @ mlp_x.float()
                        weight_sketch[li] = projected.detach().cpu().numpy()
                    if not all(np.isfinite(v).all() for v in (mlp_gate, head_gate, weight_sketch)):
                        raise ValueError('nonfinite structure gradient')
                    save_npz(view_path / f'target_window_{wi:02d}.npz', mlp_gate=mlp_gate,
                             attention_head_gate=head_gate, mlp_down_weight_gradient_projected=weight_sketch,
                             mean_self_nll=np.asarray(float(loss.detach()), dtype=np.float32))
                    del values, mlp_gate, head_gate, weight_sketch, loss
                capture.clear()
                active['capture'] = False
                del output, logits, losses, tensors, target_ids, full, embed
                meta['status'] = 'complete_observation'
                write_json(view_path / 'metadata.json', meta)
                completed += 1
                seen_groups.add(pair_id)
                counts[(row['operation'], 'views')] += 1
                counts[(row['operation'], 'eos_reached')] += int(eos_reached)
                counts[(row['operation'], 'reasoning_close_tag_present')] += int(closed_reasoning)
                counts[(row['operation'], 'max_new_tokens_reached')] += int(meta['reached_max_new_tokens'])
                counts[(row['operation'], 'target_windows')] += len(target_windows)
                state = {'status': 'running', 'completed_views': completed, 'total_generated_views': expected_views,
                         'generation_views_processed': progress['processed'],
                         'skipped_incomplete_views': progress['skipped_incomplete'],
                         'latest_family': family, 'latest_operation': row['operation'],
                         'counts': {'/'.join(k): v for k, v in counts.items()},
                         'elapsed_seconds': round(time.monotonic()-started, 1),
                         'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                         'updated_utc': datetime.now(timezone.utc).isoformat()}
                write_json(destination / 'status.json', state)
                print('TRAJECTORY_PROGRESS', json.dumps(state), flush=True)
        for hook in handles:
            hook.remove()
        manifest_path = generation / 'manifest.json'
        while not manifest_path.exists():
            status_path = generation / 'status.json'
            if status_path.exists() and json.loads(status_path.read_text()).get('status') == 'failed_or_interrupted':
                raise RuntimeError('generation failed before writing manifest')
            time.sleep(2)
        generation_manifest = json.loads(manifest_path.read_text(encoding='utf8'))
        if (generation_manifest['status'] != 'complete_generation' or generation_manifest['config_sha256'] != sha(CONFIG)
                or generation_manifest['adapter_sha256'] != sha(ROOT / checkpoint['adapter'] / 'adapter_model.safetensors')
                or generation_manifest['source_manifest_sha256'] != sha(ROOT / source_cfg['data_directory'] / 'manifest.json')):
            raise ValueError('generation provenance mismatch')
        result = {'status': 'complete_observation', 'groups': len(seen_groups), 'views': completed,
                  'skipped_incomplete_views': progress['skipped_incomplete'],
                  'generation_manifest_sha256': sha(generation / 'manifest.json'),
                  'counts': {'/'.join(k): v for k, v in counts.items()},
                  'elapsed_seconds': round(time.monotonic()-started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'checkpoint': cfg['checkpoint'], 'adapter_sha256': sha(ROOT / checkpoint['adapter'] / 'adapter_model.safetensors'),
                  'source_manifest_sha256': sha(ROOT / source_cfg['data_directory'] / 'manifest.json'),
                  'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                  'weight_projection': 'R @ gradient of actual MLP down_proj weight; fixed random sign rows across views',
                  'limitations': ['Self-generated output can be wrong, unfinished, or unfaithful; it is not a human-verified reasoning target.',
                    'Self-NLL gradients describe confidence in the sampled tokens, not supervised improvement directions.',
                    'Fixed token windows are observation units, not established thought or operation boundaries.',
                    'Projected gradients are lossy diagnostics; they cannot directly update the full weight matrix.',
                    'Input format, target length, language and family remain confounded.',
                    'Small exploratory train sample; no independent evaluation and no weight update.']}
        write_json(destination / 'summary.json', result)
        write_json(destination / 'status.json', result)
        print('TRAJECTORY_COMPLETE', json.dumps({'groups': result['groups'], 'views': completed,
              'elapsed_seconds': result['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        write_json(destination / 'failure.json', failure)
        write_json(destination / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
