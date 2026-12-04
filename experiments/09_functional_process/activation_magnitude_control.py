#!/usr/bin/env python3
"""Compare gradient-selected patch sites to equally sized high-change sites."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import time
import traceback

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
import paired_activation_patch as trace

ROOT = Path(__file__).resolve().parents[2]


def summary(values):
    if not values:
        return {'count': 0}
    a = np.asarray(values, dtype=np.float64)
    return {'count': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75)),
            'positive_count': int((a > 0).sum())}


def main():
    cfg = json.loads(trace.CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['output_directory']
    old = run / 'main'
    dest = run / 'magnitude_control_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    complete = json.loads((old / 'summary.json').read_text(encoding='utf8'))
    collection = json.loads((old / 'collection.json').read_text(encoding='utf8'))
    if (complete['status'] != 'complete_exploratory' or collection['config_sha256'] != trace.digest(trace.CONFIG)
            or collection['adapter_sha256'] != trace.digest(ROOT / cfg['adapter'] / 'adapter_model.safetensors')):
        raise ValueError('source run is incomplete or checkpoint/config changed')
    free, _ = torch.cuda.mem_get_info()
    if not torch.cuda.is_available() or free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory or CUDA unavailable')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    dest.mkdir()
    start = time.monotonic()
    try:
        pairs, data_path = trace.load_pairs(cfg)
        if trace.digest(data_path) != collection['data_sha256']:
            raise ValueError('source data changed')
        lookup = {(p['family'], p['pair_id']): p for p in pairs}
        records = collection['records']
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, ROOT / cfg['adapter'], is_trainable=False).eval()
        model.config.use_cache = False
        for p in model.parameters():
            p.requires_grad_(False)
        layers = model.get_base_model().model.layers
        n_layers, channels, heads = len(layers), int(model.config.intermediate_size), int(model.config.num_attention_heads)
        captured, mode, handles = {}, {}, []
        for li, layer in enumerate(layers):
            for kind, module in (('mlp', layer.mlp.down_proj), ('heads', layer.self_attn.o_proj)):
                def hook(mod, args, k=kind, index=li):
                    x = args[0]
                    if mode.get('capture'):
                        captured[(k, index)] = x.detach().clone()
                    edits = mode.get('edits', {}).get((k, index))
                    if edits:
                        result = x.clone()
                        source = mode['source'][(k, index)]
                        width = x.shape[-1] // heads if k == 'heads' else 1
                        for sp, tp, indices in edits:
                            features = (indices[:, None] * width + torch.arange(width, device=x.device)[None, :]).reshape(-1)
                            result[0, tp[:, None], features[None, :]] = source[0, sp[:, None], features[None, :]]
                        return (result, *args[1:])
                    return args
                handles.append(module.register_forward_pre_hook(hook))

        def forward(ids, a, b, capture=False, edits=None, source=None):
            mode.clear()
            mode.update(capture=capture, edits=edits or {}, source=source)
            captured.clear()
            input_ids = torch.tensor([ids], device='cuda', dtype=torch.long)
            logits = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
            margin = float(logits[a] - logits[b])
            return margin, dict(captured)

        sums = {family: {'mlp': np.zeros((4, n_layers, channels), dtype=np.float64),
                         'heads': np.zeros((4, n_layers, heads), dtype=np.float64)} for family in cfg['families']}
        counts = Counter()
        training = [r for r in records if r['eligible'] and r['partition'] == 'discovery']
        with torch.inference_mode():
            for i, r in enumerate(training, 1):
                pair = lookup[(r['family'], r['pair_id'])]
                sid, tid, a, b, bins = trace.inputs_and_bins(pair, cfg['aligned_position_bins'])
                _, src = forward(sid, a, b, capture=True)
                _, tgt = forward(tid, a, b, capture=True)
                for kind, width in (('mlp', channels), ('heads', heads)):
                    for li in range(n_layers):
                        for bi, block in enumerate(bins):
                            sp = torch.tensor([x for x, _ in block], device='cuda')
                            tp = torch.tensor([y for _, y in block], device='cuda')
                            delta = (src[(kind, li)][0, sp].float() - tgt[(kind, li)][0, tp].float()).abs()
                            if kind == 'heads':
                                delta = delta.reshape(len(block), heads, -1).mean(dim=(0, 2))
                            else:
                                delta = delta.mean(dim=0)
                            sums[r['family']][kind][bi, li] += delta.cpu().numpy()
                counts[r['family']] += 1
                del src, tgt
                if i % 20 == 0 or i == len(training):
                    state = {'status': 'collecting_magnitudes', 'completed_groups': i, 'total_groups': len(training),
                             'elapsed_seconds': round(time.monotonic() - start, 1)}
                    trace.write_json(dest / 'status.json', state)
                    print('MAGNITUDE_CONTROL_PROGRESS', json.dumps(state), flush=True)
        masks, overlap = {}, {}
        with np.load(old / 'selected_positions.npz', allow_pickle=False) as original:
            for family in cfg['families']:
                others = [x for x in cfg['families'] if x != family]
                if not sum(counts[x] for x in others):
                    raise ValueError('no discovery groups')
                for kind, width in (('mlp', channels), ('heads', heads)):
                    mean = sum(sums[x][kind] for x in others) / sum(counts[x] for x in others)
                    selected = original[f'{family}__{kind}__selected']
                    chosen = []
                    for bi in range(4):
                        for li in range(n_layers):
                            offset = (bi * n_layers + li) * width
                            n = int(np.sum((selected >= offset) & (selected < offset + width)))
                            chosen.extend((offset + np.argsort(-mean[bi, li], kind='stable')[:n]).tolist())
                    if len(chosen) != len(selected):
                        raise ValueError('control does not match layer/bin counts')
                    masks[(family, kind)] = np.asarray(chosen, dtype=np.int64)
                    overlap[f'{family}/{kind}'] = len(set(chosen) & set(selected.tolist()))
        np.savez(dest / 'magnitude_positions.npz', **{f'{f}__{k}': v for (f, k), v in masks.items()})
        with (old / 'interventions.jsonl').open(encoding='utf8') as f:
            old_results = {(r['family'], r['pair_id']): r for r in (json.loads(line) for line in f)}
        outputs = []
        heldout = [r for r in records if r['eligible'] and r['partition'] == 'heldout']
        with torch.inference_mode():
            for i, r in enumerate(heldout, 1):
                pair = lookup[(r['family'], r['pair_id'])]
                sid, tid, a, b, bins = trace.inputs_and_bins(pair, cfg['aligned_position_bins'])
                _, src = forward(sid, a, b, capture=True)
                baseline, _ = forward(tid, a, b)
                prior = old_results[(r['family'], r['pair_id'])]
                if not math.isclose(baseline, prior['baseline_margin'], abs_tol=1e-4):
                    raise ValueError('baseline is not reproducible')
                result = {'family': r['family'], 'pair_id': r['pair_id'], 'baseline_margin': baseline,
                          'conditions': dict(prior['conditions'])}
                for kind, width in (('mlp', channels), ('heads', heads)):
                    indices = masks[(r['family'], kind)]
                    edits = defaultdict(list)
                    for bi, block in enumerate(bins):
                        for li in range(n_layers):
                            offset = (bi*n_layers + li)*width
                            coord = indices[(indices >= offset) & (indices < offset+width)] - offset
                            if len(coord):
                                edits[(kind, li)].append((torch.tensor([x for x, _ in block], device='cuda'),
                                    torch.tensor([y for _, y in block], device='cuda'),
                                    torch.as_tensor(coord, device='cuda')))
                    margin, _ = forward(tid, a, b, edits=edits, source=src)
                    result['conditions'][f'{kind}/magnitude'] = margin - baseline
                outputs.append(result)
                del src
                if i % 10 == 0 or i == len(heldout):
                    state = {'status': 'intervening', 'completed_groups': i, 'total_groups': len(heldout),
                             'elapsed_seconds': round(time.monotonic() - start, 1)}
                    trace.write_json(dest / 'status.json', state)
                    print('MAGNITUDE_CONTROL_PROGRESS', json.dumps(state), flush=True)
        for h in handles:
            h.remove()
        with (dest / 'per_group.jsonl').open('x', encoding='utf8') as f:
            for result in outputs:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
        results = {}
        for family in cfg['families']:
            group = [x for x in outputs if x['family'] == family]
            for kind in ('mlp', 'heads'):
                results[f'{family}/{kind}/selected'] = summary([r['conditions'][kind + '/selected'] for r in group])
                results[f'{family}/{kind}/magnitude'] = summary([r['conditions'][kind + '/magnitude'] for r in group])
                results[f'{family}/{kind}/selected_minus_magnitude'] = summary([
                    r['conditions'][kind+'/selected'] - r['conditions'][kind+'/magnitude'] for r in group])
        report = {'status': 'complete_exploratory', 'counts': dict(counts), 'overlap': overlap,
                  'heldout_groups': len(outputs), 'summaries': results,
                  'elapsed_seconds': round(time.monotonic()-start, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'source_summary_sha256': trace.digest(old / 'summary.json'), 'script_sha256': trace.digest(Path(__file__)),
                  'limitations': ['Same prompt-position bin and layer quotas, but gradient-selected and magnitude-selected sites may overlap.',
                    'Reuses prior development material and teacher-forced token margin; not free-generation correctness.',
                    'Only activation replacement in Judge subcases; does not identify the full thinking process or a weight update.']}
        trace.write_json(dest / 'summary.json', report)
        trace.write_json(dest / 'status.json', report)
        print('MAGNITUDE_CONTROL_COMPLETE', len(outputs), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-start, 1)}
        trace.write_json(dest / 'failure.json', failure)
        trace.write_json(dest / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
