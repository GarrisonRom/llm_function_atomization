#!/usr/bin/env python3
"""Audit a projected channel outlier against unprojected down-proj gradients."""
from pathlib import Path
import json
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/07_neuron_channel_gradient'))
from observe import sha, write_json

LAYER, CHANNEL = 2, 1821  # zero-based; found in the exploratory 8-row projection.


def main():
    cfg_path = ROOT / 'configs/training/functional_trajectory_probe_v0_1.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    source = json.loads((ROOT / cfg['source_config']).read_text(encoding='utf8'))
    cp = next(c for c in source['checkpoints'] if c['name'] == cfg['checkpoint'])
    run = ROOT / cfg['output_directory']
    dest = run / 'exact_gradient_outlier_audit_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(2)
    logging.set_verbosity_error()
    dest.mkdir(parents=True)
    start = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / source['model'], local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(ROOT / source['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model = PeftModel.from_pretrained(base, ROOT / cp['adapter'], is_trainable=False).eval()
        model.config.use_cache = False
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        layers = model.get_base_model().model.layers
        captures, hooks = {}, []
        for li, layer in enumerate(layers):
            def pre(module, args, index=li):
                captures[('x', index)] = args[0]
                return args
            def post(module, args, output, index=li):
                captures[('y', index)] = output
                return output
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
            hooks.append(layer.mlp.down_proj.register_forward_hook(post))
        records, vectors = [], []
        for view_no in range(4):
            path = run / 'main' / f'view_{view_no:04d}'
            meta = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
            if meta['status'] != 'complete_observation':
                raise ValueError('required initial view was not completed')
            ids, prompt = meta['input_ids'], meta['prompt_tokens']
            windows = meta['target_windows']
            chosen = sorted(set((0, len(windows)//2)))
            captures.clear()
            inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
            embeddings = model.get_input_embeddings()(inputs).detach().requires_grad_(True)
            out = model(inputs_embeds=embeddings, use_cache=False)
            target = torch.tensor(ids[prompt:], dtype=torch.long, device='cuda')
            logits = out.logits[0, prompt-1:prompt-1+len(target), :].float()
            losses = F.cross_entropy(logits, target, reduction='none')
            xs = [captures[('x', i)] for i in range(len(layers))]
            ys = [captures[('y', i)] for i in range(len(layers))]
            for pos, wi in enumerate(chosen):
                w = windows[wi]
                loss = losses[w['start_in_generated']:w['end_in_generated']].mean()
                deltas = torch.autograd.grad(loss, ys, retain_graph=(pos+1 < len(chosen)))
                layer_squares = []
                channel_vector = None
                attribution = None
                for li, (x, delta) in enumerate(zip(xs, deltas)):
                    x = x[0].float()
                    delta = delta[0].float()
                    # ||D.T @ X||_F^2 = <D @ D.T, X @ X.T>.
                    exact_sq = float(((delta @ delta.T) * (x @ x.T)).sum().detach())
                    if exact_sq < -1e-5:
                        raise ValueError('numerically negative squared gradient')
                    layer_squares.append(max(0., exact_sq))
                    if li == LAYER:
                        vector = delta.T @ x[:, CHANNEL]
                        vector_sq = float(vector.square().sum().detach())
                        contributions = x[:, CHANNEL] * (delta @ vector) / max(vector_sq, 1e-30)
                        top = torch.argsort(-contributions.abs())[:5].tolist()
                        attribution = [{'position': t, 'token_id': ids[t],
                            'token': tokenizer.decode([ids[t]], skip_special_tokens=False),
                            'signed_share': float(contributions[t].detach())} for t in top]
                        channel_vector = vector.detach().cpu().numpy()
                        bos_share = float(contributions[0].detach())
                total = sum(layer_squares)
                exact_fraction = float(np.square(channel_vector.astype(np.float64)).sum()/total)
                with np.load(path / f'target_window_{wi:02d}.npz', allow_pickle=False) as old:
                    projected = old['mlp_down_weight_gradient_projected'].astype(np.float64)
                    projected_fraction = float(np.square(projected[LAYER, :, CHANNEL]).sum() / np.square(projected).sum())
                records.append({'operation': meta['operation'], 'family': meta['task_family'], 'view_no': view_no,
                    'window': wi, 'window_count': len(windows), 'sequence_length': len(ids),
                    'exact_down_proj_gradient_sq_fraction': exact_fraction,
                    'projected_down_proj_gradient_sq_fraction': projected_fraction,
                    'exact_down_proj_layer_sq_fractions': [x/total for x in layer_squares],
                    'position_zero_signed_contribution': bos_share, 'top_position_contributions': attribution})
                vectors.append(channel_vector)
                print('EXACT_OUTLIER', json.dumps(records[-1], ensure_ascii=False), flush=True)
            captures.clear()
            del out, logits, losses, xs, ys, embeddings, target, inputs
        for h in hooks:
            h.remove()
        np.save(dest / 'channel_gradient_vectors.npy', np.asarray(vectors, dtype=np.float32))
        report = {'status': 'complete_exploratory', 'records': records, 'layer_zero_based': LAYER,
                  'channel_zero_based': CHANNEL, 'elapsed_seconds': round(time.monotonic()-start, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'script_sha256': sha(Path(__file__)), 'config_sha256': sha(cfg_path),
                  'adapter_sha256': sha(ROOT / cp['adapter'] / 'adapter_model.safetensors'),
                  'limitations': ['One material with four operation views; target windows are self-generated and some truncated.',
                    'Fractions are over MLP down-proj weight gradients across layers, not all model parameters.',
                    'Position contribution is a signed projection and may be negative or greater than one.',
                    'The coordinate was chosen after viewing the 8-row projection; exploration is not a preregistered finding.',
                    'No conclusion about the channel causal role or an improved model is drawn.']}
        write_json(dest / 'summary.json', report)
        write_json(dest / 'status.json', report)
        print('EXACT_OUTLIER_AUDIT_COMPLETE', len(records), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-start, 1)}
        write_json(dest / 'failure.json', failure)
        write_json(dest / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
