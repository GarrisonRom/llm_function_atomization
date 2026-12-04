#!/usr/bin/env python3
"""Check development prompt tokenization and public Skill contract before GPU generation."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    source = data / 'development_both_views.jsonl.gz'
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development source digest mismatch')
    core_path = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'
    spec = importlib.util.spec_from_file_location('matched_generation_preflight', core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
    counts, failures = Counter(), []
    bad_json_checked = False
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_validation':
                raise ValueError('wrong split')
            public = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation',
                      'task_family', 'instruction_language', 'prompt')}
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': public['prompt']}],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False)
            saved = row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]
            if list(ids) != saved:
                raise ValueError('stored prompt tokenization differs: ' + row['sample_id'])
            state, _ = core.public_check(public, row['target'])
            counts[(row['operation'], row['task_family'], state)] += 1
            if state == 'fail':
                failures.append(row['sample_id'])
            if not bad_json_checked and (row['task_family'], row['operation']) in core.JSON_FIELDS:
                negative, _ = core.public_check(public, '{bad json')
                if negative != 'fail':
                    raise ValueError('invalid JSON was not rejected by public check')
                bad_json_checked = True
    if sum(counts.values()) != 2600 or not bad_json_checked:
        raise ValueError('incomplete tokenization or missing invalid-input case')
    dest = run / 'generation_preflight'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'passed' if not failures else 'failed', 'samples': sum(counts.values()),
              'corrected_development_sha256': sha(source), 'data_manifest_sha256': sha(data / 'manifest.json'),
              'generator_core_sha256': sha(core_path), 'preflight_script_sha256': sha(Path(__file__)),
              'invalid_json_rejected': bad_json_checked, 'reference_output_failed_public_check': failures,
              'counts': [{'keys': list(key), 'n': value} for key, value in sorted(counts.items())],
              'limitations': ['Reference acceptance is a consistency check, not independent correctness proof.',
                              'A public check can be unavailable or pass an incorrect output.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('GENERATION_PREFLIGHT', report['status'], 'samples', report['samples'],
          'reference_check_failures', len(failures), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
