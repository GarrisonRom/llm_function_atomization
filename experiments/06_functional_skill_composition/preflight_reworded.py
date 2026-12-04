#!/usr/bin/env python3
"""Validate rewritten candidate-development prompts without GPU or model outputs."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
REWORDING = ROOT / 'configs/data/functional_skill_rewording_v0_1.json'
GENERATOR = ROOT / 'experiments/06_functional_skill_composition/generate_reworded_condition.py'
CORE = ROOT / 'experiments/05_research_reset/matched_training_v1_1/generate_candidates.py'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    rules = json.loads(REWORDING.read_text(encoding='utf8'))['rules']
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    source = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development source digest mismatch')
    spec = importlib.util.spec_from_file_location('rewrite_preflight_core', CORE)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, padding_side='left')
    context_limit = int(AutoConfig.from_pretrained(ROOT / cfg['model'], local_files_only=True).max_position_embeddings)
    counts, examples, max_lengths = Counter(), {}, Counter()
    seen = set()
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != 'candidate_validation' or row['sample_id'] in seen:
                raise ValueError('wrong split or duplicate sample')
            seen.add(row['sample_id'])
            spans = [span for span in row['input_spans'] if span['role'] == 'task_instruction']
            if len(spans) != 1:
                raise ValueError('missing or ambiguous instruction span')
            span = spans[0]
            original = row['prompt']
            modified = core.reword_instruction(row, rules)
            suffix = original[span['end']:]
            if (modified == original or not modified.startswith(original[:span['start']])
                    or not modified.endswith(suffix)):
                raise ValueError('content outside instruction changed')
            old_ids = tokenizer.apply_chat_template([{'role': 'user', 'content': original}], tokenize=True,
                                                   add_generation_prompt=True, enable_thinking=False)
            if list(old_ids) != row['tokenized']['input_ids'][:row['tokenized']['prompt_length']]:
                raise ValueError('saved original prompt tokenization mismatch')
            guide = (core.GUIDANCE_ZH if row['instruction_language'] == 'zh' else core.GUIDANCE_EN)[row['operation']]
            for view, prompt in (('original', original), ('reworded', modified), ('reworded_guided', guide + '\n\n' + modified)):
                ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                                    add_generation_prompt=True, enable_thinking=False)
                max_lengths[view] = max(max_lengths[view], len(ids))
                if len(ids) + cfg['generation_max_new_tokens'] > context_limit:
                    raise ValueError('prompt plus output budget exceeds model context')
            public = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'operation',
                      'task_family', 'instruction_language')} | {'prompt': modified}
            state, _ = core.public_check(public, row['target'])
            if state == 'fail':
                raise ValueError('candidate target fails public check for ' + row['sample_id'])
            key = (row['operation'], row['task_family'], row['instruction_language'], state)
            counts[key] += 1
            example_key = (row['operation'], row['task_family'], row['instruction_language'],
                           original[span['start']:span['end']])
            replacement_end = len(modified) - len(suffix) if suffix else len(modified)
            examples[example_key] = {'operation': row['operation'], 'task_family': row['task_family'],
                'instruction_language': row['instruction_language'],
                'original': original[span['start']:span['end']],
                'rewritten': modified[span['start']:replacement_end]}
    if len(seen) != 2600:
        raise ValueError('unexpected development sample count')
    dest = run / 'reworded_preflight_v0_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    with (partial / 'instruction_pairs.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for key in sorted(examples):
            out.write(json.dumps(examples[key], ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'passed', 'samples': len(seen), 'instruction_pairs': len(examples),
              'references_sha256': sha(source), 'data_manifest_sha256': sha(data / 'manifest.json'),
              'config_sha256': sha(CONFIG), 'rewording_sha256': sha(REWORDING),
              'generator_sha256': sha(GENERATOR), 'generator_core_sha256': sha(CORE),
              'preflight_script_sha256': sha(Path(__file__)), 'instruction_pairs_sha256': sha(partial / 'instruction_pairs.jsonl'),
              'max_prompt_tokens': dict(max_lengths), 'model_context_limit': context_limit,
              'public_check_counts': [{'keys': list(key), 'n': value} for key, value in sorted(counts.items())],
              'limitations': ['Programmatic preservation of prompt sections and output contracts is not semantic equivalence review.',
                  'Uses familiar materials and task families; this is not an unseen-domain or new-source evaluation.',
                  'Retry prompts can be longer than the preflight single-turn prompts.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('REWORDED_PREFLIGHT_PASSED', len(seen), 'cases', len(examples), 'directive_pairs', flush=True)


if __name__ == '__main__':
    main()
