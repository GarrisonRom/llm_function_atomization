#!/usr/bin/env python3
"""Controlled one-step AdamW gradient intervention and real generation."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import build_controlled_function_gradient_v0_1 as build
import controlled_gradient_generation_helpers_v0_1 as helpers
import diagnose_controlled_function_gradient_v0_1 as diagnostic
import intervene_gradient_update_matching_v0_1 as matching

old, prior, diag = matching.old, matching.prior, matching.diag
OPS = build.OPERATIONS
DATA = diagnostic.DATA
PROTOCOL = ROOT/'docs/research/controlled_gradient_generation_protocol_v0_1.md'
DIAGNOSTIC = ROOT/'outputs/experiments/research_reset_v0_1/controlled_function_gradient_v0_1/diagnostic/summary.json'
BRANCHES = ('ordinary_sft', 'matched_projection', 'wrong_reference', 'random_tensorwise')
MAX_NEW_TOKENS = 144
EVAL_BATCH_SIZE = 16
CONTROL_SEED = 20261128


def focus_gradient(model, params, tokenizer, cfg, row):
    ids, fractions, _, _ = diagnostic.token_weights(row, tokenizer)
    losses, target_ids = prior.forward_losses(model, row, tokenizer, cfg)
    if ids != target_ids:
        raise ValueError('target offset ids changed')
    mask = torch.tensor([float(x > 0) for x in fractions['result']] + [0.0],
                        device='cuda', dtype=losses.dtype)
    if float(mask.sum()) <= 0:
        raise ValueError('empty result mask')
    loss = (losses * mask).sum() / mask.sum()
    if not bool(torch.isfinite(loss)):
        raise ValueError('non-finite reference loss')
    return old.unit(diag.vectorize(torch.autograd.grad(loss, params, allow_unused=True), params))


def generate(model, tokenizer, probes):
    outputs = []
    for begin in range(0, len(probes), EVAL_BATCH_SIZE):
        batch_rows = probes[begin:begin+EVAL_BATCH_SIZE]
        texts = [tokenizer.apply_chat_template([{'role': 'user', 'content': row['instruction']}],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for row in batch_rows]
        batch = tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        tails = generated[:, batch['input_ids'].shape[1]:]
        decoded = tokenizer.batch_decode(tails, skip_special_tokens=True)
        for row, tokens, text in zip(batch_rows, tails, decoded, strict=True):
            raw = text.strip()
            outputs.append({'sample_id': row['sample_id'], 'group_id': row['group_id'],
                'operation': row['operation'], 'output': raw,
                'hit_generation_limit': tokenizer.eos_token_id not in tokens.tolist(),
                'score': helpers.score(row, raw)})
    return outputs


def summarize(predictions):
    metrics = ('format_valid', 'result_exact', 'evidence_exact', 'reason_exact', 'strict_reference_match')
    result = {}
    for op in OPS:
        group = [p for p in predictions if p['operation'] == op]
        result[op] = {'n': len(group), **{metric: sum(item['score'][metric] is True for item in group)
                                         for metric in metrics},
                      'hit_generation_limit': sum(item['hit_generation_limit'] for item in group)}
    return result


def paired(left, right):
    reference = {item['sample_id']: item for item in left}
    if len(reference) != len(left) or set(reference) != {item['sample_id'] for item in right}:
        raise ValueError('prediction IDs differ')
    result = {op: {'n': 0, 'exact_output_same': 0, 'only_projection_strict_match': 0,
                   'only_ordinary_strict_match': 0} for op in OPS}
    for candidate in right:
        ordinary = reference[candidate['sample_id']]
        counter = result[candidate['operation']]
        counter['n'] += 1
        counter['exact_output_same'] += int(candidate['output'] == ordinary['output'])
        a = ordinary['score']['strict_reference_match']
        b = candidate['score']['strict_reference_match']
        counter['only_projection_strict_match'] += int(b and not a)
        counter['only_ordinary_strict_match'] += int(a and not b)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT/destination
    partial = destination.with_name(destination.name+'.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    source = json.loads(DIAGNOSTIC.read_text(encoding='utf8'))
    if source['status'] != 'complete' or source['samples_sha256'] != prior.sha(DATA/'samples.jsonl'):
        raise ValueError('completed diagnostic/data mismatch')
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    if (manifest['builder_sha256'] != prior.sha(Path(build.__file__))
            or manifest['protocol_sha256'] != prior.sha(build.PROTOCOL)):
        raise ValueError('pre-run data provenance mismatch')
    rows = prior.read_jsonl(DATA/'samples.jsonl')
    build.validate_rows(rows)
    selected = helpers.choose_material(rows)
    groups = selected['groups']
    probes = [groups[group][op] for group in selected['probe_groups'] for op in OPS]
    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model'], local_files_only=True,
                                               use_fast=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ann = json.loads((prior.ANNOTATIONS/'summary.json').read_text(encoding='utf8'))
    for name, expected in ann['tokenizer_file_sha256'].items():
        if prior.sha(ROOT/cfg['model']/name) != expected:
            raise ValueError('tokenizer mismatch: '+name)
    checkpoint = prior.SCM/'adapters'/f'token_clip_seed{matching.SEED}'/'checkpoints'/'step_0512'
    saved = torch.load(checkpoint/'optimizer_rng.pt', map_location='cpu', weights_only=True)
    if (saved['step'] != 512 or saved['seed'] != matching.SEED
            or source['checkpoint_adapter_sha256'] != prior.sha(checkpoint/'adapter/adapter_model.safetensors')
            or source['checkpoint_optimizer_sha256'] != prior.sha(checkpoint/'optimizer_rng.pt')):
        raise ValueError('checkpoint differs from diagnostic')
    torch.manual_seed(matching.SEED)
    torch.cuda.manual_seed_all(matching.SEED)
    torch.set_num_threads(4)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, checkpoint/'adapter', is_trainable=True).eval()
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in named):
        raise ValueError('unexpected trainable parameter basis')
    params = [p for _, p in named]
    originals = [p.detach().clone() for p in params]
    step, base_lr = matching.make_stepper(params, originals, saved, cfg)
    ref_groups = {op: [] for op in OPS}
    for group in selected['reference_groups']:
        for op in OPS:
            ref_groups[op].append(focus_gradient(model, params, tokenizer, cfg, groups[group][op]))
    refs = {op: old.unit(torch.stack(ref_groups[op]).mean(dim=0)) for op in OPS}
    del ref_groups
    print('CONTROLLED_GENERATION_REFERENCE_READY', len(selected['reference_groups']),
          'seconds', round(time.perf_counter()-started, 1), flush=True)
    identity = {op: op for op in OPS}
    wrong_mapping = {op: OPS[(i+1) % len(OPS)] for i, op in enumerate(OPS)}
    report = {'status': 'running', 'checkpoint_step': 512, 'training_seed': matching.SEED,
        'protocol_sha256': prior.sha(PROTOCOL), 'diagnostic_sha256': prior.sha(DIAGNOSTIC),
        'data_sha256': prior.sha(DATA/'samples.jsonl'), 'script_sha256': prior.sha(Path(__file__)),
        'helper_sha256': prior.sha(Path(helpers.__file__)), 'config_sha256': prior.sha(prior.CONFIG),
        'checkpoint_adapter_sha256': prior.sha(checkpoint/'adapter/adapter_model.safetensors'),
        'checkpoint_optimizer_sha256': prior.sha(checkpoint/'optimizer_rng.pt'),
        'reference_groups': selected['reference_groups'], 'update_batches': selected['update_batches'],
        'probe_groups': selected['probe_groups'], 'probe_ids': [row['sample_id'] for row in probes],
        'base_optimizer_lr': base_lr, 'generation': {'do_sample': False, 'thinking': False,
        'max_new_tokens': MAX_NEW_TOKENS, 'batch_size': EVAL_BATCH_SIZE}, 'batches': {},
        'limitations': ['One checkpoint and four related local updates; not completed new training.',
            'Same 64 synthetic probes repeated across batches and branches, not independent observations.',
            'Groups are disjoint but share templates; no final test, multilingual or real-world transfer.',
            'Automatic exact-string scoring may reject valid paraphrases and is not human reasoning review.',
            'Reference-result tokens are auto-marked candidates, not established functional tokens.',
            'Matching changes learning rate and perturbation magnitude; tensor-level matching is not ensured.',
            'The method only runs if diagnostics completed, not selected using probe outcomes.']}
    review = []
    for batch_i, batch_groups in enumerate(selected['update_batches']):
        grouped = {op: [] for op in OPS}
        for group in batch_groups:
            for op in OPS:
                grouped[op].append(old.full_gradient(model, params, groups[group][op], tokenizer, cfg))
        gradients = {op: torch.stack(grouped[op]).mean(dim=0) for op in OPS}
        ordinary = torch.stack([gradients[op] for op in OPS]).mean(dim=0)
        projection = old.scale_norm(old.project_groups(gradients, refs, identity), ordinary)
        wrong = old.scale_norm(old.project_groups(gradients, refs, wrong_mapping), ordinary)
        perturbation = projection - ordinary
        magnitude = float(torch.linalg.vector_norm(perturbation))
        if magnitude <= 1e-20:
            raise ValueError('zero projection perturbation')
        wrong_direction = old.unit(wrong-ordinary)*magnitude
        random_direction = old.unit(matching.randomize_per_tensor(perturbation, params, CONTROL_SEED+batch_i))*magnitude
        ordinary_delta, ordinary_preclip = step(ordinary)
        projection_delta, projection_preclip = step(projection)
        wrong_vector, wrong_delta, wrong_geom = matching.calibrate(step, ordinary, wrong_direction,
                                                                  ordinary_delta, projection_delta)
        random_vector, random_delta, random_geom = matching.calibrate(step, ordinary, random_direction,
                                                                      ordinary_delta, projection_delta)
        del wrong_delta, random_delta
        branches = {'ordinary_sft': (ordinary, 1.0, None),
                    'matched_projection': (projection, 1.0, None),
                    'wrong_reference': (wrong_vector, wrong_geom['lr_multiplier'], wrong_geom),
                    'random_tensorwise': (random_vector, random_geom['lr_multiplier'], random_geom)}
        target_norm = float(torch.linalg.vector_norm(projection_delta.double()))
        target_angle = matching.angle(projection_delta, ordinary_delta)
        outcomes = {}
        for name in BRANCHES:
            vector, multiplier, geometry = branches[name]
            delta, preclip = step(vector, multiplier)
            norm = float(torch.linalg.vector_norm(delta.double()))
            angle = matching.angle(delta, ordinary_delta)
            if geometry is not None:
                norm_error = abs(norm/target_norm-1)
                angle_error = abs(angle-target_angle)
                geometry['replayed_norm_relative_error'] = norm_error
                geometry['replayed_angle_absolute_error'] = angle_error
                geometry['replayed_match_pass'] = norm_error <= 0.02 and angle_error <= max(0.002, 0.1*target_angle)
            predictions = generate(model, tokenizer, probes)
            outcomes[name] = {'actual_update_l2': norm, 'angle_to_ordinary_radians': angle,
                'preclip_gradient_l2': preclip, 'lr_multiplier': multiplier, 'geometry': geometry,
                'metrics': summarize(predictions), 'predictions': predictions}
            print('CONTROLLED_GENERATION_BRANCH', batch_i, name,
                  'seconds', round(time.perf_counter()-started, 1), flush=True)
            del delta
        with torch.no_grad():
            for p, original in zip(params, originals, strict=True):
                p.copy_(original)
        comparisons = paired(outcomes['ordinary_sft']['predictions'], outcomes['matched_projection']['predictions'])
        ordinary_predictions = {p['sample_id']: p for p in outcomes['ordinary_sft']['predictions']}
        sample_index = {p['sample_id']: p for p in probes}
        for prediction in outcomes['matched_projection']['predictions']:
            baseline = ordinary_predictions[prediction['sample_id']]
            if baseline['output'] != prediction['output']:
                row = sample_index[prediction['sample_id']]
                review.append({'status': 'unreviewed', 'batch': batch_i, 'sample': row,
                               'ordinary': baseline, 'projection': prediction,
                               'human_review': {'status': 'unreviewed', 'reviewer': None,
                                                'ordinary_assessment': None, 'projection_assessment': None, 'notes': None}})
        report['batches'][str(batch_i)] = {'groups': batch_groups, 'ordinary_preclip': ordinary_preclip,
            'projection_preclip': projection_preclip, 'projection_target_norm': target_norm,
            'projection_target_angle_radians': target_angle, 'branches': outcomes, 'paired': comparisons}
        print('CONTROLLED_GENERATION_BATCH_COMPLETE', batch_i,
              'match_pass', wrong_geom['replayed_match_pass'], random_geom['replayed_match_pass'],
              'seconds', round(time.perf_counter()-started, 1), flush=True)
    with (partial/'changed_outputs_review.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for item in review:
            out.write(json.dumps(item, ensure_ascii=False)+'\n')
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter()-started,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                   'changed_outputs_review_sha256': prior.sha(partial/'changed_outputs_review.jsonl')})
    (partial/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('CONTROLLED_GENERATION_COMPLETE', destination, prior.sha(destination/'summary.json'), flush=True)


if __name__ == '__main__':
    main()
