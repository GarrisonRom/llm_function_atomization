#!/usr/bin/env python3
"""Check whether candidate-site activation patch changes actual Judge text.

This is a mechanistic intervention: each target input receives activations from
its contrasting source input. It is not a usable model or parameter update.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import time
import traceback

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
import compare_order_generation as generation
import paired_activation_patch as trace

ROOT = Path(__file__).resolve().parents[2]


def main():
    cfg = json.loads(trace.CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['output_directory']
    old = run / 'main'
    dest = run / 'patch_generation_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    collection = json.loads((old / 'collection.json').read_text(encoding='utf8'))
    previous = json.loads((old / 'summary.json').read_text(encoding='utf8'))
    if (previous['status'] != 'complete_exploratory' or collection['config_sha256'] != trace.digest(trace.CONFIG)
            or collection['adapter_sha256'] != trace.digest(ROOT / cfg['adapter'] / 'adapter_model.safetensors')):
        raise ValueError('source results, checkpoint or config mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    logging.set_verbosity_error()
    dest.mkdir()
    started = time.monotonic()
    try:
        pairs, data = trace.load_pairs(cfg)
        if collection['data_sha256'] != trace.digest(data):
            raise ValueError('source data changed')
        lookup = {(p['family'], p['pair_id']): p for p in pairs}
        records = [r for r in collection['records'] if r['eligible'] and r['partition'] == 'heldout']
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
        evaluator, evaluator_path = generation.load_evaluator()
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model = PeftModel.from_pretrained(model, ROOT / cfg['adapter'], is_trainable=False).eval()
        model.config.use_cache = True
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
                        # With KV caching, only the first forward sees the prompt;
                        # later one-token decoding steps must not be patched here.
                        if x.shape[1] == 1:
                            return args
                        if x.shape[1] != mode['target_prompt_length']:
                            raise ValueError('unexpected cached generation sequence length')
                        out = x.clone()
                        source = mode['source'][(k, index)]
                        width = x.shape[-1] // heads if k == 'heads' else 1
                        for sp, tp, coords in edits:
                            features = (coords[:, None] * width + torch.arange(width, device=x.device)[None, :]).reshape(-1)
                            out[0, tp[:, None], features[None, :]] = source[0, sp[:, None], features[None, :]]
                        return (out, *args[1:])
                    return args
                handles.append(module.register_forward_pre_hook(hook))
        with np.load(old / 'selected_positions.npz', allow_pickle=False) as a:
            masks = {name: a[name].copy() for name in a.files}
        counters = defaultdict(Counter)
        conditions = ('baseline', 'mlp_selected', 'mlp_random_0', 'heads_selected', 'heads_random_0')
        with (dest / 'generations.jsonl').open('x', encoding='utf8') as stream, torch.inference_mode():
            for number, record in enumerate(records, 1):
                pair = lookup[(record['family'], record['pair_id'])]
                _, _, _, _, bins = trace.inputs_and_bins(pair, cfg['aligned_position_bins'])
                s_enc, t_enc = pair['source']['tokenized'], pair['target']['tokenized']
                source_ids = s_enc['input_ids'][:s_enc['prompt_length']]
                target_ids = t_enc['input_ids'][:t_enc['prompt_length']]
                captured.clear()
                mode.clear()
                mode['capture'] = True
                model(input_ids=torch.tensor([source_ids], device='cuda', dtype=torch.long), use_cache=False)
                source = dict(captured)
                source_verdict = json.loads(pair['source']['target'])['verdict']
                result = {'family': record['family'], 'pair_id': record['pair_id'],
                          'target_sample_id': pair['target']['sample_id'], 'source_verdict': source_verdict,
                          'target_verdict': json.loads(pair['target']['target'])['verdict'], 'conditions': {}}
                for name in conditions:
                    edits = defaultdict(list)
                    if name != 'baseline':
                        kind, selection = name.split('_', 1)
                        width = channels if kind == 'mlp' else heads
                        indices = masks[f"{pair['family']}__{kind}__{selection}"]
                        for bi, block in enumerate(bins):
                            for li in range(n_layers):
                                offset = (bi*n_layers + li)*width
                                coords = indices[(indices >= offset) & (indices < offset+width)] - offset
                                if len(coords):
                                    edits[(kind, li)].append((torch.tensor([x for x, _ in block], device='cuda'),
                                        torch.tensor([y for _, y in block], device='cuda'),
                                        torch.as_tensor(coords, device='cuda')))
                    mode.clear()
                    mode.update(edits=edits, source=source, target_prompt_length=len(target_ids))
                    input_ids = torch.tensor([target_ids], device='cuda', dtype=torch.long)
                    output = model.generate(input_ids=input_ids, do_sample=False, max_new_tokens=generation.MAX_NEW_TOKENS,
                                            use_cache=True, pad_token_id=tokenizer.eos_token_id)
                    ids = output[0, len(target_ids):].tolist()
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    metrics = evaluator.evaluate(pair['target'], text)['metrics']
                    try:
                        obj = json.loads(text)
                        actual = obj.get('verdict') if isinstance(obj, dict) else None
                    except (ValueError, TypeError):
                        actual = None
                    result['conditions'][name] = {'response': text, 'metrics': metrics,
                        'matches_source_verdict': actual == source_verdict if isinstance(actual, str) else None,
                        'generated_tokens': len(ids), 'hit_token_limit': len(ids) >= generation.MAX_NEW_TOKENS}
                    c = counters[(pair['family'], name)]
                    c['groups'] += 1
                    c['format_valid'] += metrics.get('format_valid') is True
                    c['verdict_matches_target'] += metrics.get('conclusion_reference_match') is True
                    c['verdict_unavailable'] += metrics.get('conclusion_reference_match') is None
                    c['evidence_matches_target'] += metrics.get('evidence_reference_match') is True
                    c['evidence_unavailable'] += metrics.get('evidence_reference_match') is None
                    c['verdict_matches_source'] += actual == source_verdict
                    c['hit_token_limit'] += len(ids) >= generation.MAX_NEW_TOKENS
                for name in conditions[1:]:
                    before = result['conditions']['baseline']['metrics'].get('conclusion_reference_match')
                    after = result['conditions'][name]['metrics'].get('conclusion_reference_match')
                    if before is True and after is False:
                        counters[(pair['family'], name)]['target_correct_to_wrong'] += 1
                    if before is False and after is True:
                        counters[(pair['family'], name)]['target_wrong_to_correct'] += 1
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                del source
                mode.clear()
                if number % 10 == 0 or number == len(records):
                    status = {'status': 'generating', 'completed_groups': number, 'total_groups': len(records),
                              'elapsed_seconds': round(time.monotonic()-started, 1),
                              'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3)}
                    trace.write_json(dest / 'status.json', status)
                    print('PATCH_GENERATION_PROGRESS', json.dumps(status), flush=True)
        for h in handles:
            h.remove()
        report = {'status': 'complete_exploratory', 'groups': len(records), 'conditions': list(conditions),
                  'counts': {'/'.join(k): dict(v) for k, v in counters.items()},
                  'elapsed_seconds': round(time.monotonic()-started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'source_summary_sha256': trace.digest(old / 'summary.json'),
                  'source_masks_sha256': trace.digest(old / 'selected_positions.npz'),
                  'script_sha256': trace.digest(Path(__file__)), 'evaluator_sha256': trace.digest(evaluator_path),
                  'limitations': ['Mechanistic patch uses the contrasting source input; not a deployable training method.',
                    'Only groups previously eligible under teacher-forced score are included; exploratory development only.',
                    'Selected locations are changed together; no single neuron or head is causally isolated.',
                    'Strict reference matching does not fully evaluate natural-language evidence semantics.',
                    'KV cache patches source-matched prompt positions only on the initial prompt pass.']}
        trace.write_json(dest / 'summary.json', report)
        trace.write_json(dest / 'status.json', report)
        print('PATCH_GENERATION_COMPLETE', len(records), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        trace.write_json(dest / 'failure.json', failure)
        trace.write_json(dest / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
