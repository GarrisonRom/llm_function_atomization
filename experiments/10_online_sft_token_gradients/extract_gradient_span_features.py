#!/usr/bin/env python3
"""Build layer-held-out token-gradient Gram matrices from a finished SFT capture.

No model is loaded, no text is generated and no gradient is recomputed. Stored
raw gradients are the sole input. Low-norm flags are applied later, so the
saved Gram matrices can be inspected under more than one declared threshold.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer


ROOT = Path.cwd()
CONFIG = ROOT / 'configs/training/gradient_span_discovery_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
    os.replace(tmp, path)


def gram_for_layers(all_gradients, coords, layer_set):
    blocks = [all_gradients[:, c['start']:c['end']] for c in coords if c['layer'] in layer_set]
    if not blocks:
        raise ValueError('No gradients for selected layer subset')
    values = torch.cat(blocks, dim=1)
    # Scale each row before squaring, to avoid underflow on small saved vectors.
    maxabs = torch.amax(torch.abs(values), dim=1)
    divisor = torch.where(maxabs > 0, maxabs, torch.ones_like(maxabs))
    values.div_(divisor[:, None])
    scaled_norm = torch.linalg.vector_norm(values, dim=1)
    norms = maxabs * scaled_norm
    unit_divisor = torch.where(scaled_norm > 0, scaled_norm, torch.ones_like(scaled_norm))
    values.div_(unit_divisor[:, None])
    gram = values @ values.T
    if not bool(torch.isfinite(gram).all()) or not bool(torch.isfinite(norms).all()):
        raise ValueError('Non-finite Gram matrix or gradient norms')
    diagonal = torch.diagonal(gram)
    valid = maxabs > 0
    max_diag_error = float(torch.max(torch.abs(diagonal[valid] - 1.0))) if bool(valid.any()) else None
    return gram.cpu().numpy(), norms.cpu().numpy().astype(np.float64), max_diag_error


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source = ROOT / cfg['source_capture']
    dest = ROOT / cfg['output_directory']
    if dest.exists():
        raise FileExistsError('Refusing to overwrite existing output: ' + str(dest))
    capture = json.loads((source / 'summary.json').read_text(encoding='utf8'))
    if capture.get('status') != 'complete':
        raise ValueError('Source SFT capture is incomplete')
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .45:
        raise RuntimeError('CUDA unavailable or memory fraction exceeds authorized limit')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('Insufficient free GPU memory')
    if shutil.disk_usage(dest.parent).free < cfg['disk_min_remaining_gib'] * 1024**3:
        raise RuntimeError('Insufficient disk reserve')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg['model_tokenizer'], local_files_only=True)
    if tok.eos_token_id is None:
        raise ValueError('Tokenizer has no EOS token')
    raw_coords = json.loads((source / 'parameter_coordinates.json').read_text(encoding='utf8'))
    coords = []
    for coord in raw_coords['coordinates']:
        match = re.search(r'\.layers\.(\d+)\.self_attn\.', coord['name'])
        if not match:
            raise ValueError('Unknown parameter coordinate: ' + coord['name'])
        coords.append({**coord, 'layer': int(match.group(1))})
    a, b = set(cfg['boundary_layers']), set(cfg['heldout_parameter_layers'])
    if a & b or a | b != {c['layer'] for c in coords}:
        raise ValueError('Layer partition does not cover each recorded layer exactly once')
    metas = sorted((source / 'sequences').glob('*/metadata.json'))
    if len(metas) != capture['completed_sequences']:
        raise ValueError('Unexpected number of sequence metadata files')
    dest.mkdir(parents=True)
    (dest / 'features').mkdir()
    started = time.monotonic()
    contract = {'experiment_id': cfg['experiment_id'], 'config': cfg,
                'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                'source_summary_sha256': sha(source / 'summary.json'),
                'source_plan_sha256': sha(source / 'plan.json'),
                'source_coordinates_sha256': sha(source / 'parameter_coordinates.json'),
                'source_sequences': len(metas), 'recorded_parameter_count': raw_coords['selected_count'],
                'boundary_parameter_count': sum(c['end'] - c['start'] for c in coords if c['layer'] in a),
                'heldout_parameter_count': sum(c['end'] - c['start'] for c in coords if c['layer'] in b),
                'eos_token_id': tok.eos_token_id, 'torch_version': torch.__version__,
                'matmul_precision': 'float32; TF32 disabled',
                'created_utc': datetime.now(timezone.utc).isoformat()}
    write_json(dest / 'contract.json', contract)
    state = {'status': 'running', 'completed_sequences': 0, 'total_sequences': len(metas)}
    write_json(dest / 'feature_status.json', state)
    try:
        for path in metas:
            meta = json.loads(path.read_text(encoding='utf8'))
            if meta.get('status') != 'complete_sequence':
                raise ValueError('Incomplete SFT source sequence')
            target_ids = list(meta['target_token_ids'])
            if cfg['exclude_terminal_eos']:
                if not target_ids or target_ids[-1] != tok.eos_token_id:
                    raise ValueError('Expected terminal EOS in source')
                target_ids = target_ids[:-1]
            source_array = np.load(path.parent / 'token_gradients.npy', mmap_mode='r')
            if list(source_array.shape) != meta['gradient_shape'] or source_array.dtype != np.float32:
                raise ValueError('Unexpected source gradient array')
            if len(target_ids) < 1:
                raise ValueError('No non-EOS target positions')
            cpu_values = np.array(source_array[:len(target_ids)], copy=True)
            gpu_values = torch.from_numpy(cpu_values).to('cuda')
            gram_a, norms_a, diag_a = gram_for_layers(gpu_values, coords, a)
            gram_b, norms_b, diag_b = gram_for_layers(gpu_values, coords, b)
            outfile = dest / 'features' / f"step_{meta['step']:04d}_seq_{meta['sequence_in_batch']:02d}.npz"
            tmp = outfile.with_name(outfile.name + '.partial')
            with tmp.open('wb') as out:
                np.savez_compressed(out, gram_boundary=gram_a, gram_heldout=gram_b,
                                    norm_boundary=norms_a, norm_heldout=norms_b,
                                    target_ids=np.asarray(target_ids, dtype=np.int64))
            os.replace(tmp, outfile)
            info = {key: meta[key] for key in ('step', 'sequence_in_batch', 'pair_id', 'sample_id',
                                                'operation', 'task_family', 'language', 'target_tokens')}
            info.update({'analyzed_tokens_excluding_eos': len(target_ids), 'feature_file': outfile.name,
                         'boundary_diag_max_error': diag_a, 'heldout_diag_max_error': diag_b,
                         'source_reconstruction_relative_error': meta['gradient_reconstruction_relative_error']})
            with (dest / 'features.jsonl').open('a', encoding='utf8', newline='\n') as out:
                out.write(json.dumps(info, ensure_ascii=False, allow_nan=False) + '\n')
            state.update({'completed_sequences': state['completed_sequences'] + 1,
                          'current_step': meta['step'], 'current_sequence': meta['sequence_in_batch'],
                          'elapsed_seconds': round(time.monotonic() - started, 1),
                          'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                          'updated_utc': datetime.now(timezone.utc).isoformat()})
            if state['completed_sequences'] % 8 == 0:
                write_json(dest / 'feature_status.json', state)
                print('FEATURE_PROGRESS', json.dumps(state, ensure_ascii=False), flush=True)
            del gpu_values, cpu_values, source_array, gram_a, gram_b, norms_a, norms_b
        state.update({'status': 'complete', 'elapsed_seconds': round(time.monotonic() - started, 1),
                      'updated_utc': datetime.now(timezone.utc).isoformat()})
        write_json(dest / 'feature_status.json', state)
        print('FEATURE_COMPLETE', json.dumps(state, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update({'status': 'failed', 'exception_type': type(exc).__name__, 'message': str(exc),
                      'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic() - started, 1)})
        write_json(dest / 'feature_status.json', state)
        raise


if __name__ == '__main__':
    main()
