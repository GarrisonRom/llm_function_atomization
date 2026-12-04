#!/usr/bin/env python3
"""Verify reuse contracts and train only the corrected Judge specialist."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
OLD_CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    old = json.loads(OLD_CONFIG.read_text(encoding='utf8'))
    unchanged = ('model', 'seed', 'operations', 'target_modules', 'lora_r', 'lora_alpha',
                 'lora_dropout', 'train_epochs', 'micro_batch_size', 'gradient_accumulation_steps',
                 'learning_rate', 'weight_decay', 'clip_threshold', 'reduction', 'sort_window',
                 'gradient_sketch_dimensions', 'gradient_sketch_seed', 'telemetry_shard_steps',
                 'gpu_min_free_gib', 'gpu_max_memory_fraction')
    mismatches = [key for key in unchanged if cfg[key] != old[key]]
    if mismatches:
        raise ValueError('training configuration is not matched: ' + repr(mismatches))
    run = ROOT / cfg['run_directory']
    data = ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    audit = json.loads((run / 'data_audit/summary.json').read_text(encoding='utf8'))
    if (audit['status'] != 'candidate_reference_contract_audit_passed'
            or audit['data_manifest_sha256'] != sha(data / 'manifest.json')):
        raise ValueError('data audit is missing, failed, or stale')
    provenance = {}
    for op in ('produce', 'choose', 'change'):
        source = data / f'train_{op}.jsonl.gz'
        if sha(source) != manifest['files'][source.name]['source_sha256']:
            raise ValueError('a reused specialist training set changed: ' + op)
        folder = ROOT / cfg['previous_ordinary_directory'] / op
        result_path = folder / 'result.json'
        result = json.loads(result_path.read_text(encoding='utf8'))
        weights = folder / 'adapter/adapter_model.safetensors'
        if (result.get('status') != 'complete' or result.get('operation') != op
                or result.get('data_sha256') != sha(source)
                or result.get('config_sha256') != sha(OLD_CONFIG)
                or result.get('train_samples') != 2500 or not weights.is_file()):
            raise ValueError('incomplete or mismatched previous adapter: ' + op)
        provenance[op] = {'folder': str(folder.relative_to(ROOT)), 'result_sha256': sha(result_path),
                          'weights_sha256': sha(weights), 'data_sha256': sha(source)}
    record = {'status': 'verified_unchanged_training_data_and_config', 'reused_adapters': provenance,
              'old_config_sha256': sha(OLD_CONFIG), 'new_config_sha256': sha(CONFIG),
              'corrected_data_manifest_sha256': sha(data / 'manifest.json'),
              'data_audit_sha256': sha(run / 'data_audit/summary.json'),
              'note': 'The three adapters were trained previously and are reused without modifying them.'}
    provenance_path = run / 'reused_adapter_provenance.json'
    with provenance_path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    original = ROOT / 'experiments/05_research_reset/matched_training_v1_1/train_ordinary.py'
    spec = importlib.util.spec_from_file_location('ordinary_training_original', original)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG = CONFIG
    sys.argv = [str(original), '--operation', 'judge']
    module.main()
    result = run / 'ordinary/judge/result.json'
    if not result.exists() or json.loads(result.read_text(encoding='utf8')).get('status') != 'complete':
        raise RuntimeError('corrected Judge trainer returned without a completed result')
    print('CORRECTED_JUDGE_COMPLETE', str(result.relative_to(ROOT)), flush=True)


if __name__ == '__main__':
    main()
