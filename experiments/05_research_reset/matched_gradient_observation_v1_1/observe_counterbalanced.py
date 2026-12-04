#!/usr/bin/env python3
"""Record paired alternate gradients after the original matched run is complete."""
from __future__ import annotations

from collections import Counter
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
import observe

CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('judge', 'choose')
MAX_GPU_FRACTION = .50
MIN_FREE_GIB = 16.5


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def groups(path):
    current = []
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if current and row['pair_id'] != current[0]['pair_id']:
                if len(current) != 2 or tuple(r['operation'] for r in current) != OPS:
                    raise ValueError('invalid alternate group')
                yield current
                current = []
            current.append(row)
    if current:
        if len(current) != 2 or tuple(r['operation'] for r in current) != OPS:
            raise ValueError('invalid last alternate group')
        yield current


def original_row(path, sample_id):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] == sample_id:
                return row
    raise ValueError('replay source sample not found')


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    alternate_base = base / 'counterbalanced_observation_v1_1'
    data = alternate_base / 'data'
    data_path = data / 'manifest.json'
    prepared = json.loads(data_path.read_text(encoding='utf8'))
    main_prepared_path = base / 'data/manifest.json'
    main_prepared = json.loads(main_prepared_path.read_text(encoding='utf8'))
    original_gradients = base / 'gradients'
    original_manifest_path = original_gradients / 'manifest.json'
    original_manifest = json.loads(original_manifest_path.read_text(encoding='utf8'))
    if (prepared['status'] != 'complete_candidate_alternatives_unreviewed'
            or prepared['config_sha256'] != sha(CONFIG)
            or prepared['original_prepared_manifest_sha256'] != sha(main_prepared_path)
            or original_manifest['status'] != 'complete_unreviewed_gradient_observation'
            or original_manifest['provenance']['prepared_manifest_sha256'] != sha(main_prepared_path)
            or original_manifest['provenance']['script_sha256'] != sha(Path(observe.__file__))
            or original_manifest['torch_version'] != torch.__version__):
        raise ValueError('original data, observer, or torch version mismatch')
    for split in SPLITS:
        if sha(data / prepared['files'][split]['path']) != prepared['files'][split]['sha256']:
            raise ValueError('alternate data hash mismatch')
        if sha(base / 'data' / main_prepared['files'][split]['path']) != main_prepared['files'][split]['sha256']:
            raise ValueError('original data hash mismatch')
    adapter = ROOT / cfg['checkpoint_adapter']
    if sha(adapter / 'adapter_model.safetensors') != main_prepared['checkpoint_adapter_sha256']:
        raise ValueError('checkpoint mismatch')
    if sha(ROOT / cfg['model'] / 'config.json') != original_manifest['provenance']['model_config_sha256']:
        raise ValueError('model config mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    other_pids = observe.gpu_others()
    if other_pids and os.environ.get('MATCHED_GRADIENT_ALLOW_GPU_SHARING') != '1':
        raise RuntimeError('GPU occupied; sharing was not enabled')
    free, _total = torch.cuda.mem_get_info()
    if free < MIN_FREE_GIB * 1024**3:
        raise RuntimeError('insufficient free GPU memory for the limited extra observation')
    if torch.cuda.get_device_name(0) != original_manifest['gpu']:
        raise ValueError('GPU model differs from original gradient run')
    torch.cuda.set_per_process_memory_fraction(MAX_GPU_FRACTION)
    torch.set_num_threads(2)
    torch.manual_seed(cfg['sketch_seed'])
    torch.cuda.manual_seed_all(cfg['sketch_seed'])
    out = alternate_base / 'gradients'
    partial = out.with_name(out.name + '.partial')
    if out.exists():
        raise FileExistsError(out)
    partial.mkdir(parents=True, exist_ok=True)
    lock = (partial / 'run.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance = {'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                  'observe_script_sha256': sha(Path(observe.__file__)),
                  'alternate_manifest_sha256': sha(data_path), 'original_gradient_manifest_sha256': sha(original_manifest_path),
                  'adapter_sha256': main_prepared['checkpoint_adapter_sha256'],
                  'sketch_seed': cfg['sketch_seed'], 'projection_dimensions': cfg['projection_dimensions'],
                  'max_gpu_fraction': MAX_GPU_FRACTION}
    prov_path = partial / 'provenance.json'
    if prov_path.exists():
        if json.loads(prov_path.read_text(encoding='utf8')) != provenance:
            raise ValueError('partial provenance mismatch')
    else:
        observe.write_json_atomic(prov_path, provenance)
    shard_dir = partial / 'groups'
    shard_dir.mkdir(exist_ok=True)
    print('COUNTERBALANCED_LOAD_MODEL', 'free_gib', round(free / 2**30, 2),
          'gpu_fraction', MAX_GPU_FRACTION, flush=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True).eval()
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not named or any('.q_proj.' not in name and '.v_proj.' not in name for name, _ in named):
        raise ValueError('unexpected trainable coordinates')
    coordinates = [{'name': name, 'shape': list(parameter.shape), 'dtype': str(parameter.dtype)}
                   for name, parameter in named]
    if coordinates != json.loads((original_gradients / 'coordinates.json').read_text(encoding='utf8')):
        raise ValueError('parameter coordinates differ from original observation')
    params = [parameter for _, parameter in named]
    size = sum(parameter.numel() for parameter in params)
    generator = torch.Generator(device='cuda').manual_seed(cfg['sketch_seed'])
    dim = cfg['projection_dimensions']
    buckets = torch.randint(dim, (size,), generator=generator, dtype=torch.int64, device='cuda')
    signs = torch.randint(2, (size,), generator=generator, dtype=torch.int8, device='cuda').float().mul_(2).sub_(1)

    first = next(groups(data / prepared['files']['candidate_train']['path']))[0]
    original = original_row(base / 'data' / main_prepared['files']['candidate_train']['path'], first['original_sample_id'])
    filename = hashlib.sha256(first['pair_id'].encode('utf8')).hexdigest() + '.npz'
    with np.load(original_gradients / 'groups' / filename, allow_pickle=False) as archive:
        saved_meta = json.loads(archive['metadata'].tobytes())
        matches = [i for i, row in enumerate(saved_meta['records']) if row['sample_id'] == original['sample_id']]
        if len(matches) != 1:
            raise ValueError('original replay gradient missing')
        old = archive['full_sketches'][matches[0]].copy()
    _, recomputed, _, _, _ = observe.observe_one(model, params, original, buckets, signs, dim, False, False)
    norm_old, norm_new = float(np.linalg.norm(old)), float(np.linalg.norm(recomputed))
    if min(norm_old, norm_new) <= 1e-20:
        raise ValueError('zero replay gradient')
    replay_cosine = float(np.dot(old, recomputed) / (norm_old * norm_new))
    replay_relative_l2 = float(np.linalg.norm(old - recomputed) / norm_old)
    if replay_cosine < .999 or replay_relative_l2 > .03:
        raise ValueError('original sketch replay differs: ' + repr((replay_cosine, replay_relative_l2)))
    replay = {'original_sample_id': original['sample_id'], 'cosine': replay_cosine,
              'relative_l2': replay_relative_l2, 'min_cosine': .999, 'max_relative_l2': .03}
    print('COUNTERBALANCED_REPLAY', json.dumps(replay), flush=True)

    started, last_update = time.monotonic(), 0.0
    counts, completed, processed = Counter(), 0, 0
    for split in SPLITS:
        for records in groups(data / prepared['files'][split]['path']):
            family = records[0]['task_family']
            pair = records[0]['pair_id']
            if any(row['split'] != split or row['task_family'] != family or row['pair_id'] != pair for row in records):
                raise ValueError('alternate group provenance mismatch')
            anchor = counts[(split, family)]
            counts[(split, family)] += 1
            shard = shard_dir / (hashlib.sha256(pair.encode('utf8')).hexdigest() + '.npz')
            if shard.exists():
                completed += 1
                continue
            row_meta, full, roles, owners, exact_full, exact_indices, exact_roles, exact_role_indices = [], [], [], [], [], [], [], []
            for index, row in enumerate(records):
                meta, sketch, role_sketches, exact, exact_role = observe.observe_one(
                    model, params, row, buckets, signs, dim, anchor < 2, anchor == 0)
                for name in ('original_sample_id', 'original_intervention_value', 'intervention_factor', 'intervention_value'):
                    meta[name] = row[name]
                row_meta.append(meta)
                full.append(sketch)
                roles.extend(role_sketches)
                owners.extend([index] * len(role_sketches))
                if exact is not None:
                    exact_full.append(exact)
                    exact_indices.append(index)
                if exact_role is not None:
                    exact_roles.append(exact_role)
                    exact_role_indices.append(index)
            meta = {'pair_id': pair, 'split': split, 'family': family, 'records': row_meta}
            temporary = shard.with_name(shard.name + '.tmp.' + str(os.getpid()))
            with temporary.open('xb') as stream:
                np.savez(stream, metadata=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf8'), dtype=np.uint8),
                         full_sketches=np.stack(full), role_sketches=np.stack(roles),
                         role_sample_indices=np.asarray(owners, dtype=np.int8),
                         exact_full=np.stack(exact_full) if exact_full else np.empty((0, 0), dtype=np.float32),
                         exact_full_indices=np.asarray(exact_indices, dtype=np.int8),
                         exact_roles=np.stack(exact_roles) if exact_roles else np.empty((0, 0), dtype=np.float32),
                         exact_role_indices=np.asarray(exact_role_indices, dtype=np.int8))
            os.replace(temporary, shard)
            completed += 1
            processed += 1
            now = time.monotonic()
            if now - last_update >= 20:
                status = {'status': 'running', 'completed_groups': completed, 'total_groups': prepared['groups'],
                          'processed_this_session': processed, 'elapsed_seconds': round(now - started, 1),
                          'split': split, 'family': family, 'pid': os.getpid(),
                          'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3)}
                observe.write_json_atomic(alternate_base / 'gradient_status.json', status)
                print('COUNTERBALANCED_PROGRESS', json.dumps(status), flush=True)
                last_update = now
    if completed != prepared['groups']:
        raise ValueError('alternate group count mismatch')
    manifest = {'status': 'complete_unreviewed_counterbalanced_gradient_observation', 'groups': completed,
                'samples': completed * 2, 'family_counts': [{'keys': list(k), 'count': v} for k, v in sorted(counts.items())],
                'provenance': provenance, 'original_sketch_replay': replay, 'trainable_parameters': size,
                'projection_dimensions': dim, 'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__,
                'elapsed_seconds_current_session': round(time.monotonic() - started, 1),
                'limitations': ['Single fixed-checkpoint Q/V LoRA teacher-forced target gradients.',
                                'Factorial alternate views reuse the same materials and are not independent.',
                                'Character roles and target labels are automatic candidates, not human reviewed.',
                                'Answer tokens and prompts still differ; this is not a direct reasoning trace.',
                                'Sketch validation must include exact alternate anchors before interpretation.']}
    observe.write_json_atomic(partial / 'manifest.json', manifest)
    os.replace(partial, out)
    observe.write_json_atomic(alternate_base / 'gradient_status.json', {'status': 'complete', 'completed_groups': completed,
                                                                         'total_groups': prepared['groups'], 'pid': os.getpid()})
    print('COUNTERBALANCED_COMPLETE', completed, completed * 2, flush=True)


if __name__ == '__main__':
    main()
