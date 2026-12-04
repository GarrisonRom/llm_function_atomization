#!/usr/bin/env python3
"""Causal forward interventions at train-selected MLP sites and input spans."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

from observe import ROOT, sha, write_json

CONFIG = ROOT / 'configs/training/matched_span_structure_probe_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')
SCALE = 0.5


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {'n_groups': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source_cfg = json.loads((ROOT / cfg['source_config']).read_text(encoding='utf8'))
    checkpoint = next(x for x in source_cfg['checkpoints'] if x['name'] == cfg['checkpoint'])
    run = ROOT / cfg['output_directory']
    source, analysis = run / 'main', run / 'span_analysis_v0_1'
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf8'))
    summary = json.loads((analysis / 'summary.json').read_text(encoding='utf8'))
    if (manifest['status'] != 'complete_observation' or summary['status'] != 'complete_exploratory'
            or summary['selected_positions_sha256'] != sha(analysis / 'selected_positions.npz')):
        raise ValueError('source or selected positions missing')
    if sha(ROOT / checkpoint['adapter'] / 'adapter_model.safetensors') != manifest['adapter_sha256']:
        raise ValueError('checkpoint changed since observation')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    out = run / 'span_intervention_v0_1'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    started = time.monotonic()
    try:
        layers_n = manifest['layers']
        channels = manifest['mlp_channels_per_layer']
        masks = {}
        with np.load(analysis / 'selected_positions.npz', allow_pickle=False) as selected:
            for fi, family in enumerate(cfg['families']):
                for oi, op in enumerate(OPS):
                    own = selected[f'mlp__{family}__{op}'].astype(np.int64)
                    if len(own) != 256 or len(set(own.tolist())) != len(own):
                        raise ValueError('unexpected selected position count')
                    own_mask = np.zeros(layers_n * channels, dtype=np.bool_)
                    own_mask[own] = True
                    choices = {'selected': own}
                    rng = np.random.default_rng(cfg['seed'] + fi * 100 + oi + 9081)
                    for j in range(3):
                        parts = []
                        for layer in range(layers_n):
                            count = int(np.sum(own // channels == layer))
                            candidates = np.arange(layer * channels, (layer + 1) * channels)
                            candidates = candidates[~own_mask[candidates]]
                            parts.extend(rng.choice(candidates, count, replace=False).tolist())
                        choices[f'random_{j}'] = np.asarray(parts, dtype=np.int64)
                    for name, idx in choices.items():
                        if (len(idx) != len(own) or not np.array_equal(
                                np.bincount(idx // channels, minlength=layers_n),
                                np.bincount(own // channels, minlength=layers_n))):
                            raise ValueError('random mask not layer matched')
                        mask = torch.zeros(layers_n * channels, device='cuda', dtype=torch.bfloat16)
                        mask[torch.as_tensor(idx, device='cuda')] = 1
                        masks[(family, op, name)] = (mask.reshape(layers_n, channels), idx)
        model = AutoModelForCausalLM.from_pretrained(ROOT / source_cfg['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, ROOT / checkpoint['adapter'], is_trainable=False).eval()
        model.config.use_cache = False
        layers = model.get_base_model().model.layers
        active, hooks = {}, []
        for layer_index, layer in enumerate(layers):
            def intervene(module, args, index=layer_index):
                if not active:
                    return args
                x = args[0]
                token_mask = active['token_mask'].reshape(1, -1, 1)
                channel_mask = active['mask'][index].reshape(1, 1, -1)
                return (x * (1 - (1 - SCALE) * token_mask * channel_mask), *args[1:])
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(intervene))
        groups = []
        with (out / 'per_span.jsonl').open('x', encoding='utf8') as stream, torch.inference_mode():
            for file in sorted(source.glob('group_*.json')):
                group = json.loads(file.read_text(encoding='utf8'))
                if group['split'] != 'candidate_validation':
                    continue
                family, rows = group['family'], []
                with np.load(file.with_suffix('.npz'), allow_pickle=False) as observed:
                    for view in group['views']:
                        op, ids, prompt = view['operation'], view['input_ids'], view['prompt_length']
                        observed_mlp = observed[op + '_mlp']
                        inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
                        targets = torch.tensor(ids[prompt:], dtype=torch.long, device='cuda')
                        def reference_nll():
                            logits = model(input_ids=inputs, use_cache=False).logits[0,
                                prompt - 1:prompt - 1 + len(targets), :].float()
                            result = float(F.cross_entropy(logits, targets, reduction='mean'))
                            if not math.isfinite(result):
                                raise ValueError('nonfinite NLL')
                            return result
                        active.clear()
                        baseline = reference_nll()
                        group_values = defaultdict(list)
                        for span_index, span in enumerate(view['spans']):
                            if 'shared_span_id' not in span:
                                continue
                            token_mask = torch.zeros(len(ids), device='cuda', dtype=torch.bfloat16)
                            token_mask[span['start']:span['end']] = 1
                            record = {'pair_id': group['pair_id'], 'family': family, 'operation': op,
                                      'shared_span_id': span['shared_span_id'], 'start': span['start'],
                                      'end': span['end'], 'baseline_reference_nll': baseline, 'conditions': {}}
                            for name in ('selected', 'random_0', 'random_1', 'random_2'):
                                mask, indices = masks[(family, op, name)]
                                active.update({'token_mask': token_mask, 'mask': mask})
                                val = reference_nll()
                                grad = observed_mlp[span_index].reshape(-1)
                                prediction = float((SCALE - 1) * grad[indices].sum(dtype=np.float64))
                                record['conditions'][name] = {'reference_nll_change': val - baseline,
                                                              'first_order_prediction': prediction}
                                group_values[name].append(val - baseline)
                            active.clear()
                            stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                        rows.append({'operation': op, 'means': {name: float(np.mean(vals))
                                     for name, vals in group_values.items()}})
                groups.append({'pair_id': group['pair_id'], 'family': family, 'views': rows})
                stream.flush()
                state = {'status': 'running', 'completed_groups': len(groups), 'total_groups': 40,
                         'elapsed_seconds': round(time.monotonic() - started, 1),
                         'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                         'updated_utc': datetime.now(timezone.utc).isoformat()}
                write_json(out / 'status.json', state)
                print('SPAN_INTERVENTION_PROGRESS', json.dumps(state), flush=True)
        for hook in hooks:
            hook.remove()
        buckets = defaultdict(list)
        for group in groups:
            for row in group['views']:
                own = row['means']['selected']
                random = float(np.mean([row['means'][f'random_{i}'] for i in range(3)]))
                buckets[(group['family'], row['operation'], 'selected')].append(own)
                buckets[(group['family'], row['operation'], 'random_mean')].append(random)
                buckets[(group['family'], row['operation'], 'selected_minus_random')].append(own - random)
        report = {'status': 'complete_exploratory', 'groups': len(groups), 'scale': SCALE,
                  'gate_scope': 'one exact shared input span at a time',
                  'summaries': {'/'.join(k): stats(v) for k, v in buckets.items()},
                  'per_span_sha256': sha(out / 'per_span.jsonl'), 'config_sha256': sha(CONFIG),
                  'selected_positions_sha256': sha(analysis / 'selected_positions.npz'),
                  'elapsed_seconds': round(time.monotonic() - started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'limitations': ['A temporary activation-gate intervention is not a permanent parameter update.',
                      'Teacher-forced reference NLL is not task correctness or generation quality.',
                      'Shared input spans can include common instructions and formatting, not only task material.',
                      'The selected coordinates use operation labels and other training families.',
                      'Ten groups per held-out family are exploratory; no independent final test used.']}
        write_json(out / 'summary.json', report)
        write_json(out / 'status.json', report)
        print('SPAN_INTERVENTION_COMPLETE', json.dumps({'groups': len(groups),
              'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        write_json(out / 'failure.json', failure)
        write_json(out / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
