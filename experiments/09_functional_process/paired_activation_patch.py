#!/usr/bin/env python3
"""Trace a controlled Judge contrast through prompt positions and model sites.

The token-score margin is a behavioral probe, not a definition of a reasoning
span. Activations and their local score derivatives locate candidates; exact
activation replacement in held-out groups evaluates those candidates. No model
parameter is trained or edited and no final-test data are opened.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import gzip
import json
import math
import time
import traceback

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_process_patch_v0_1.json'


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(path)


def rank(*parts):
    return sha256('|'.join(parts).encode('utf8')).hexdigest()


def extract_parts(row):
    text = row['prompt']
    return [(s['role'], text[s['start']:s['end']]) for s in row['input_spans']]


def load_pairs(cfg):
    source = ROOT / cfg['source_data_directory'] / 'development_both_views.jsonl.gz'
    manifest = json.loads((source.parent / 'manifest.json').read_text(encoding='utf8'))
    if digest(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development data digest mismatch')
    with gzip.open(source, 'rt', encoding='utf8') as f:
        rows = [json.loads(line) for line in f]
    originals = {r['sample_id']: r for r in rows if r['operation'] == 'judge'
                 and 'original_sample_id' not in r and r['task_family'] in cfg['families']}
    pairs = defaultdict(list)
    for other in rows:
        if (other['operation'] != 'judge' or 'original_sample_id' not in other
                or other['task_family'] not in cfg['families']):
            continue
        parent = originals.get(other['original_sample_id'])
        if parent is None or parent['split'] != 'candidate_validation' or other['split'] != parent['split']:
            raise ValueError('counterbalanced parent or split missing')
        if any(parent[k] != other[k] for k in ('pair_id', 'task_family', 'material_sha256', 'group_keys')):
            raise ValueError('counterbalanced provenance mismatch')
        a, b = extract_parts(parent), extract_parts(other)
        if [x[0] for x in a] != [x[0] for x in b]:
            raise ValueError('input span roles differ')
        if [(k, v) for k, v in a if k != 'candidate_response'] != [
                (k, v) for k, v in b if k != 'candidate_response']:
            raise ValueError('more than candidate response changed')
        if json.loads(parent['target'])['verdict'] == json.loads(other['target'])['verdict']:
            raise ValueError('verdict did not change')
        # Alternate direction to avoid always importing the same semantic verdict.
        if int(rank(cfg['ordering_seed'], parent['pair_id'])[:8], 16) % 2:
            parent, other = other, parent
        pairs[parent['task_family']].append((parent, other))
    result = []
    for family in cfg['families']:
        values = sorted(pairs[family], key=lambda p: rank(cfg['ordering_seed'], family, p[0]['pair_id']))
        if len(values) != cfg['groups_per_family']:
            raise ValueError('unexpected pair count for ' + family + ': ' + str(len(values)))
        for i, (source_row, target_row) in enumerate(values):
            result.append({'family': family, 'pair_id': source_row['pair_id'], 'source': source_row,
                           'target': target_row,
                           'partition': 'discovery' if i < cfg['discovery_groups_per_family'] else 'heldout'})
    return result, source


def inputs_and_bins(pair, bin_count):
    source, target = pair['source']['tokenized'], pair['target']['tokenized']
    sp = source['input_ids'][:source['prompt_length']]
    tp = target['input_ids'][:target['prompt_length']]
    sy = source['input_ids'][source['prompt_length']:]
    ty = target['input_ids'][target['prompt_length']:]
    i = 0
    while i < min(len(sy), len(ty)) and sy[i] == ty[i]:
        i += 1
    if i == min(len(sy), len(ty)):
        raise ValueError('no contrastive reference token')
    # Only align an identical prefix and suffix: repeated tokens inside the
    # changed candidate can otherwise be spuriously paired by diff algorithms.
    prefix = 0
    while prefix < min(len(sp), len(tp)) and sp[prefix] == tp[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < len(sp) - prefix and suffix < len(tp) - prefix
           and sp[-1 - suffix] == tp[-1 - suffix]):
        suffix += 1
    matches = [(j, j) for j in range(prefix)] + [
        (len(sp) - suffix + j, len(tp) - suffix + j) for j in range(suffix)]
    if len(matches) < bin_count:
        raise ValueError('not enough aligned prompt tokens')
    bins = [part.tolist() for part in np.array_split(np.asarray(matches, dtype=np.int64), bin_count)]
    for block in bins:
        if any(sp[x] != tp[y] for x, y in block):
            raise ValueError('unequal aligned token')
    return sp + sy[:i], tp + ty[:i], int(sy[i]), int(ty[i]), bins


def stats(values):
    if not values:
        return {'count': 0}
    a = np.asarray(values, dtype=np.float64)
    return {'count': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75))}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .4:
        raise RuntimeError('CUDA unavailable or requested GPU fraction exceeds limit')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    out = ROOT / cfg['output_directory'] / 'main'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / 'shards').mkdir()
    started = time.monotonic()
    try:
        pairs, data_path = load_pairs(cfg)
        base = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, ROOT / cfg['adapter'], is_trainable=False).eval()
        model.config.use_cache = False
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        layers = model.get_base_model().model.layers
        n_layers = len(layers)
        n_channels = int(model.config.intermediate_size)
        n_heads = int(model.config.num_attention_heads)
        handles, mode, captured = [], {}, {}
        for layer_i, layer in enumerate(layers):
            for kind, module in (('mlp', layer.mlp.down_proj), ('heads', layer.self_attn.o_proj)):
                def hook(mod, args, k=kind, index=layer_i):
                    x = args[0]
                    if mode.get('capture'):
                        captured[(k, index)] = x if mode.get('gradient') else x.detach().clone()
                    edit = mode.get('edit', {}).get((k, index))
                    if edit:
                        result = x.clone()
                        src = mode['source'][(k, index)]
                        width = x.shape[-1] // n_heads if k == 'heads' else 1
                        for source_pos, target_pos, coords in edit:
                            feature_ids = (coords[:, None] * width + torch.arange(width, device=x.device)[None, :]).reshape(-1)
                            result[0, target_pos[:, None], feature_ids[None, :]] = src[0, source_pos[:, None], feature_ids[None, :]]
                        return (result, *args[1:])
                    return args
                handles.append(module.register_forward_pre_hook(hook))

        def score(ids, one, two, capture=False, gradient=False, edit=None, source=None):
            captured.clear()
            mode.clear()
            mode.update(capture=capture, gradient=gradient, edit=edit or {}, source=source)
            tokens = torch.tensor([ids], device='cuda', dtype=torch.long)
            if gradient:
                embeddings = model.get_input_embeddings()(tokens).detach().requires_grad_(True)
                output = model(inputs_embeds=embeddings, use_cache=False)
            else:
                output = model(input_ids=tokens, use_cache=False)
            logit = output.logits[0, -1].float()
            margin = logit[one] - logit[two]
            return margin, dict(captured)

        records, count = [], Counter()
        for number, pair in enumerate(pairs, 1):
            sid, tid, source_token, target_token, bins = inputs_and_bins(pair, cfg['aligned_position_bins'])
            with torch.no_grad():
                source_margin, source_cache = score(sid, source_token, target_token, capture=True)
                source_margin = float(source_margin)
            with torch.enable_grad():
                target_margin, target_cache = score(tid, source_token, target_token, capture=True, gradient=True)
                keys = [(kind, i) for kind in ('mlp', 'heads') for i in range(n_layers)]
                grads = torch.autograd.grad(target_margin, [target_cache[key] for key in keys])
                target_margin = float(target_margin.detach())
            if not math.isfinite(source_margin) or not math.isfinite(target_margin):
                raise ValueError('nonfinite behavioral contrast')
            gap = source_margin - target_margin
            eligible = source_margin > 0 and target_margin < 0 and gap >= .2
            record = {'pair_id': pair['pair_id'], 'family': pair['family'], 'partition': pair['partition'],
                      'source_sample_id': pair['source']['sample_id'], 'target_sample_id': pair['target']['sample_id'],
                      'source_margin': source_margin, 'target_margin': target_margin, 'eligible': eligible,
                      'matched_prompt_tokens_per_bin': [len(b) for b in bins]}
            if eligible:
                attributions = {'mlp': np.zeros((len(bins), n_layers, n_channels), dtype=np.float32),
                                'heads': np.zeros((len(bins), n_layers, n_heads), dtype=np.float32)}
                for key, grad in zip(keys, grads):
                    kind, layer_i = key
                    for bi, block in enumerate(bins):
                        src_pos = torch.tensor([x for x, _ in block], device='cuda', dtype=torch.long)
                        tgt_pos = torch.tensor([y for _, y in block], device='cuda', dtype=torch.long)
                        delta = source_cache[key][0, src_pos].float() - target_cache[key][0, tgt_pos].float()
                        contrib = delta * grad[0, tgt_pos].float()
                        if kind == 'heads':
                            contrib = contrib.reshape(len(block), n_heads, -1).sum(dim=(0, 2))
                        else:
                            contrib = contrib.sum(dim=0)
                        attributions[kind][bi, layer_i] = (contrib / gap).detach().cpu().numpy()
                if not all(np.isfinite(x).all() for x in attributions.values()):
                    raise ValueError('nonfinite attribution')
                filename = rank(pair['family'], pair['pair_id']) + '.npz'
                with (out / 'shards' / filename).open('xb') as f:
                    np.savez_compressed(f, **attributions)
                record['attribution_file'] = filename
            records.append(record)
            count[(pair['family'], pair['partition'], 'total')] += 1
            count[(pair['family'], pair['partition'], 'eligible')] += int(eligible)
            del source_cache, target_cache, grads
            mode.clear()
            if number % 10 == 0 or number == len(pairs):
                state = {'status': 'collecting', 'completed_groups': number, 'total_groups': len(pairs),
                         'eligible': sum(r['eligible'] for r in records), 'elapsed_seconds': round(time.monotonic()-started, 1),
                         'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3)}
                write_json(out / 'status.json', state)
                print('PROCESS_TRACE_PROGRESS', json.dumps(state), flush=True)
        write_json(out / 'collection.json', {'records': records, 'data_sha256': digest(data_path),
                   'config_sha256': digest(CONFIG), 'script_sha256': digest(Path(__file__)),
                   'adapter_sha256': digest(ROOT / cfg['adapter'] / 'adapter_model.safetensors')})

        # Candidate selection only uses other task families' discovery groups.
        masks = {}
        mask_arrays = {}
        widths = {'mlp': n_channels, 'heads': n_heads}
        for family_index, family in enumerate(cfg['families']):
            train = [r for r in records if r['eligible'] and r['partition'] == 'discovery' and r['family'] != family]
            if not train:
                raise ValueError('no eligible discovery examples for ' + family)
            sums = {'mlp': np.zeros((cfg['aligned_position_bins'], n_layers, n_channels), dtype=np.float64),
                    'heads': np.zeros((cfg['aligned_position_bins'], n_layers, n_heads), dtype=np.float64)}
            for r in train:
                with np.load(out / 'shards' / r['attribution_file'], allow_pickle=False) as arr:
                    for kind in sums:
                        sums[kind] += arr[kind]
            for kind, keep in (('mlp', cfg['top_mlp_locations']), ('heads', cfg['top_attention_head_locations'])):
                average = sums[kind] / len(train)
                ranked = np.argsort(-average.reshape(-1), kind='stable')
                chosen_list, counts_by_bin_layer = [], Counter()
                for idx in ranked:
                    bucket = int(idx) // widths[kind]
                    # Ensures an equal-size disjoint random control exists.
                    if counts_by_bin_layer[bucket] >= widths[kind] // 2:
                        continue
                    chosen_list.append(int(idx))
                    counts_by_bin_layer[bucket] += 1
                    if len(chosen_list) == keep:
                        break
                if len(chosen_list) != keep:
                    raise ValueError('not enough candidate locations')
                chosen = np.asarray(chosen_list, dtype=np.int64)
                choices = {'selected': chosen}
                selected_set = set(chosen.tolist())
                rng = np.random.default_rng(cfg['random_seed'] + family_index * 10 + (kind == 'heads'))
                for rep in range(cfg['random_controls']):
                    trial = []
                    for bi in range(cfg['aligned_position_bins']):
                        for li in range(n_layers):
                            offset = (bi * n_layers + li) * widths[kind]
                            n = int(np.sum((chosen >= offset) & (chosen < offset + widths[kind])))
                            allowed = [offset + j for j in range(widths[kind]) if offset + j not in selected_set]
                            if n > len(allowed):
                                raise ValueError('not enough disjoint layer-and-bin matched random sites')
                            trial.extend(rng.choice(allowed, n, replace=False).tolist())
                    choices[f'random_{rep}'] = np.asarray(trial, dtype=np.int64)
                for name, indices in choices.items():
                    mask_arrays[f'{family}__{kind}__{name}'] = indices
                    masks[(family, kind, name)] = indices
        np.savez(out / 'selected_positions.npz', **mask_arrays)

        pair_lookup = {(p['family'], p['pair_id']): p for p in pairs}
        outcomes = []
        for record in records:
            if not record['eligible'] or record['partition'] != 'heldout':
                continue
            pair = pair_lookup[(record['family'], record['pair_id'])]
            sid, tid, source_token, target_token, bins = inputs_and_bins(pair, cfg['aligned_position_bins'])
            with torch.no_grad():
                _, source_cache = score(sid, source_token, target_token, capture=True)
                baseline, target_cache = score(tid, source_token, target_token, capture=True)
                baseline = float(baseline)
                row = {'pair_id': record['pair_id'], 'family': record['family'], 'baseline_margin': baseline,
                       'source_margin': record['source_margin'], 'conditions': {}}
                for kind in ('mlp', 'heads'):
                    for name in ('selected',) + tuple(f'random_{j}' for j in range(cfg['random_controls'])) + ('self',):
                        index_name = 'selected' if name == 'self' else name
                        indices = masks[(pair['family'], kind, index_name)]
                        edits = defaultdict(list)
                        for bi in range(len(bins)):
                            for li in range(n_layers):
                                offset = (bi * n_layers + li) * widths[kind]
                                coords = indices[(indices >= offset) & (indices < offset + widths[kind])] - offset
                                if not len(coords):
                                    continue
                                src_pos = torch.tensor([x for x, _ in bins[bi]], device='cuda', dtype=torch.long)
                                tgt_pos = torch.tensor([y for _, y in bins[bi]], device='cuda', dtype=torch.long)
                                if name == 'self':
                                    src_pos = tgt_pos
                                edits[(kind, li)].append((src_pos, tgt_pos,
                                    torch.as_tensor(coords, device='cuda', dtype=torch.long)))
                        margin, _ = score(tid, source_token, target_token, edit=edits,
                                          source=target_cache if name == 'self' else source_cache)
                        row['conditions'][kind + '/' + name] = float(margin) - baseline
                outcomes.append(row)
            if len(outcomes) % 10 == 0:
                state = {'status': 'intervening', 'completed_groups': len(outcomes),
                         'total_eligible_heldout': sum(r['eligible'] and r['partition'] == 'heldout' for r in records),
                         'elapsed_seconds': round(time.monotonic()-started, 1),
                         'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3)}
                write_json(out / 'status.json', state)
                print('PROCESS_PATCH_PROGRESS', json.dumps(state), flush=True)
            mode.clear()
        for h in handles:
            h.remove()
        with (out / 'interventions.jsonl').open('x', encoding='utf8') as f:
            for row in outcomes:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        summaries = {}
        for family in cfg['families']:
            group = [r for r in outcomes if r['family'] == family]
            for kind in ('mlp', 'heads'):
                for name in ('selected',) + tuple(f'random_{j}' for j in range(cfg['random_controls'])) + ('self',):
                    summaries[f'{family}/{kind}/{name}'] = stats([r['conditions'][f'{kind}/{name}'] for r in group])
                summaries[f'{family}/{kind}/selected_minus_random_mean'] = stats([
                    r['conditions'][f'{kind}/selected'] - np.mean([
                        r['conditions'][f'{kind}/random_{j}'] for j in range(cfg['random_controls'])]) for r in group])
        report = {'status': 'complete_exploratory', 'counts': {'/'.join(k): v for k, v in count.items()},
                  'heldout_intervention_groups': len(outcomes), 'summaries': summaries,
                  'elapsed_seconds': round(time.monotonic()-started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'data_sha256': digest(data_path), 'config_sha256': digest(CONFIG),
                  'script_sha256': digest(Path(__file__)),
                  'adapter_sha256': digest(ROOT / cfg['adapter'] / 'adapter_model.safetensors'),
                  'limits': ['Judge subcases only; task families and outputs are not the whole four-function problem.',
                    'Behavior probe is first differing verdict-token logit margin under a shared forced prefix, not free-generation correctness.',
                    'Locations are supervised by contrastive target logits, not unsupervised discovered thought segments.',
                    'Input bins are matched token positions, not predefined decision or answer spans.',
                    'Activation patching mixes states from distinct inputs and does not imply a complete function circuit.',
                    'Prior development data were reused and labels have not all received independent human review.',
                    'Model parameters were not changed; no direct parameter direction was applied.']}
        write_json(out / 'summary.json', report)
        write_json(out / 'status.json', report)
        print('PROCESS_PATCH_COMPLETE', json.dumps({'groups': len(outcomes), 'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        write_json(out / 'failure.json', failure)
        write_json(out / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
