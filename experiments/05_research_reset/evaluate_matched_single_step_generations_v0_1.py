#!/usr/bin/env python3
"""Generate on held-out candidate-dev examples after calibrated local steps."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import intervene_gradient_update_matching_v0_1 as matching
import run_corrected_location_v0_2 as corrected

old, prior, diag = matching.old, matching.prior, matching.diag
OPS = matching.OPS
STEPS = (512, 1024)
CONTROL_SEED = matching.CONTROL_SEED
SOURCE = ROOT/'outputs/experiments/research_reset_v0_1/gradient_update_matching_v0_1/summary.json'


def evaluate(model, tok, probes, cfg):
    jobs = [{'messages': [{'role': 'user', 'content': row['instruction']}]} for row, _ in probes]
    out = corrected.pilot.old_eval.generate(model, tok, jobs, cfg)
    return [{'sample_id': row['sample_id'], 'operation': row['operation'], 'task_kind': row['task_kind'],
             'language': row['language'], 'output': item['text'], 'hit_generation_limit': item['hit_generation_limit'],
             'score': corrected.score(row, item['text'])}
            for (row, _), item in zip(probes, out, strict=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    source = json.loads(SOURCE.read_text(encoding='utf8'))
    if source['status'] != 'complete':
        raise ValueError('matched geometry experiment incomplete')
    cfg = json.loads(prior.CONFIG.read_text(encoding='utf8'))
    eval_cfg = json.loads((ROOT/cfg['location_config']).read_text(encoding='utf8'))
    data = ROOT/cfg['data_directory']
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf8'))
    train_path = data/'mixed_candidate_train.jsonl'
    ann_path = prior.ANNOTATIONS/'annotations.jsonl'
    ann_summary = json.loads((prior.ANNOTATIONS/'summary.json').read_text(encoding='utf8'))
    if (prior.sha(train_path) != manifest['sample_sha256'] or source['data_sha256'] != prior.sha(train_path)
            or source['annotation_sha256'] != prior.sha(ann_path)
            or ann_summary['source_sha256'] != prior.sha(train_path)
            or ann_summary['config_sha256'] != prior.sha(prior.CONFIG)):
        raise ValueError('provenance mismatch')
    dev = []
    for op in OPS:
        path = data/f'{op}_candidate_validation.jsonl'
        if prior.sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('candidate dev checksum mismatch')
        dev.extend(prior.read_jsonl(path))
    tok = AutoTokenizer.from_pretrained(ROOT/cfg['model'], local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    for name, expected in ann_summary['tokenizer_file_sha256'].items():
        if prior.sha(ROOT/cfg['model']/name) != expected:
            raise ValueError('tokenizer changed: '+name)
    chosen = old.select(prior.read_jsonl(train_path), prior.read_jsonl(ann_path), dev, tok, cfg)
    nll_probes = matching.fresh_probes(dev, chosen, tok, cfg)
    if [r['sample_id'] for r, _ in nll_probes] != [r['sample_id'] for r in source['samples']['fresh_probe']]:
        raise ValueError('NLL-probe selection changed')
    probes = matching.fresh_probes(dev, {**chosen, 'nll_probe': nll_probes}, tok, cfg)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    report = {'status': 'running', 'source_update_matching_sha256': prior.sha(SOURCE),
        'training_seed': matching.SEED, 'checkpoints': list(STEPS),
        'script_sha256': prior.sha(Path(__file__)), 'generation': 'greedy, thinking disabled',
        'evaluation_config_sha256': prior.sha(ROOT/cfg['location_config']),
        'scorer_sha256': prior.sha(Path(corrected.__file__)),
        'original_scorer_sha256': prior.sha(Path(corrected.pilot.old_eval.__file__)),
        'probes': [{'sample_id': r['sample_id'], 'operation': r['operation'], 'task_kind': r['task_kind'],
                    'language': r['language'], 'group_keys': r['group_keys']} for r, _ in probes],
        'states': {}, 'limitations': [
            'Post-hoc exploratory generation after seeing earlier local NLL results.',
            'One seed and independent local one-step updates, not completed new training runs.',
            'The same 64 candidate-dev probes are reused in all local branches, not independent test observations.',
            'Known disjoint group keys do not rule out unknown duplicates or earlier project usage of these dev examples.',
            'Automated proxy scores do not independently validate reference labels, semantic reasons, or full task capability.',
            'Python checks finite public/hidden tests; exact redaction requires matching all characters.',
            'The calibrated controls change gradient magnitude and learning rate; equal global norm and angle do not match all coordinates.'
        ]}
    wrong_mapping = {op: OPS[(i+1)%len(OPS)] for i, op in enumerate(OPS)}
    for checkpoint_step in STEPS:
        cp = prior.SCM/'adapters'/f'token_clip_seed{matching.SEED}'/'checkpoints'/f'step_{checkpoint_step:04d}'
        saved = torch.load(cp/'optimizer_rng.pt', map_location='cpu', weights_only=True)
        source_state = source['states'][f'step{checkpoint_step:04d}']
        if (prior.sha(cp/'adapter/adapter_model.safetensors') != source_state['checkpoint_adapter_sha256']
                or prior.sha(cp/'optimizer_rng.pt') != source_state['checkpoint_optimizer_sha256']):
            raise ValueError('checkpoint differs from geometry source')
        base = AutoModelForCausalLM.from_pretrained(ROOT/cfg['model'], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, cp/'adapter', is_trainable=True).eval()
        params = [p for _, p in model.named_parameters() if p.requires_grad]
        originals = [p.detach().clone() for p in params]
        step, _ = matching.make_stepper(params, originals, saved, cfg)
        groups = {op: [] for op in OPS}
        for row, ann in chosen['reference']:
            vector, _ = prior.get_gradients(model, params, row, ann, tok, cfg, need_full=False)
            groups[row['operation']].append(old.unit(vector))
        refs = {op: old.unit(torch.stack(groups[op]).mean(dim=0)) for op in OPS}
        state = {'batches': {}}
        for batch_i in range(4):
            grouped = {op: [] for op in OPS}
            for row, _ in chosen[f'update{batch_i}']:
                grouped[row['operation']].append(old.full_gradient(model, params, row, tok, cfg))
            gradients = {op: torch.stack(grouped[op]).mean(dim=0) for op in OPS}
            ordinary = torch.stack([gradients[op] for op in OPS]).mean(dim=0)
            projection = old.scale_norm(old.project_groups(gradients, refs, {op: op for op in OPS}), ordinary)
            wrong = old.scale_norm(old.project_groups(gradients, refs, wrong_mapping), ordinary)
            perturb = projection - ordinary
            magnitude = float(torch.linalg.vector_norm(perturb))
            wrong_direction = old.unit(wrong - ordinary) * magnitude
            random_direction = old.unit(matching.randomize_per_tensor(perturb, params,
                CONTROL_SEED + 10*checkpoint_step + batch_i)) * magnitude
            batch_source = source_state['batches'][str(batch_i)]
            branches = {
                'ordinary_sft': (ordinary, 1.0), 'matched_projection': (projection, 1.0),
                'wrong_reference': (ordinary + batch_source['controls']['wrong_reference']['alpha'] * wrong_direction,
                                    batch_source['controls']['wrong_reference']['lr_multiplier']),
                'random_tensorwise': (ordinary + batch_source['controls']['random_tensorwise']['alpha'] * random_direction,
                                      batch_source['controls']['random_tensorwise']['lr_multiplier']),
            }
            batch = {}
            ordinary_delta = target_delta = None
            for branch, (vector, multiplier) in branches.items():
                delta, preclip = step(vector, multiplier)
                if branch == 'ordinary_sft':
                    ordinary_delta = delta.clone()
                if branch == 'matched_projection':
                    target_delta = delta.clone()
                norm = float(torch.linalg.vector_norm(delta.double()))
                info = {'preclip_gradient_l2': preclip, 'actual_update_l2': norm,
                        'angle_to_ordinary_radians': matching.angle(delta, ordinary_delta)}
                if branch in ('wrong_reference', 'random_tensorwise'):
                    target_norm = float(torch.linalg.vector_norm(target_delta.double()))
                    target_angle = matching.angle(target_delta, ordinary_delta)
                    error = abs(info['angle_to_ordinary_radians']-target_angle)
                    tolerance = max(0.002, 0.1*target_angle)
                    info.update({'norm_relative_error': abs(norm/target_norm-1),
                                 'angle_absolute_error_radians': error, 'angle_tolerance_radians': tolerance,
                                 'match_pass': abs(norm/target_norm-1) <= 0.02 and error <= tolerance})
                info['predictions'] = evaluate(model, tok, probes, eval_cfg)
                batch[branch] = info
                del delta
            with torch.no_grad():
                for p, original in zip(params, originals, strict=True):
                    p.copy_(original)
            state['batches'][str(batch_i)] = batch
            print('MATCHED_GENERATION_BATCH_COMPLETE', checkpoint_step, batch_i,
                  {b: batch[b].get('match_pass') for b in ('wrong_reference','random_tensorwise')},
                  round(time.perf_counter()-started, 1), flush=True)
        report['states'][f'step{checkpoint_step:04d}'] = state
        del refs, groups, params, model, base, originals, step
        torch.cuda.empty_cache()
    report.update({'status': 'complete', 'elapsed_seconds': time.perf_counter()-started,
                   'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})
    (partial/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    os.replace(partial, dest)
    print('MATCHED_GENERATION_COMPLETE', dest, prior.sha(dest/'summary.json'), flush=True)


if __name__ == '__main__':
    main()
