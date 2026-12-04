#!/usr/bin/env python3
"""Build an explicitly small, assistant-screened capture pilot from source candidates.

This is an exploratory quality-control artifact, not a vetted corpus. Source
targets are copied verbatim, and source/model/human provenance is retained.
No test reference, model-generated replacement target, or gradient span label
is used. It must not overwrite any previous dataset or incomplete staging area.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import unicodedata

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / 'configs/data/natural_gradient_pilot_v0_1.json'
HELP = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
DECISION = ROOT / 'data/processed/gradient_process_candidates/v0.7_natural_decision_review'
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.8_manual_screened_pilot'
STAGE = DEST.with_name(DEST.name + '.partial')
TOKENIZER = ROOT / 'models/base/qwen3_1_7b'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def read_gzip(path):
    with gzip.open(path, 'rt', encoding='utf8') as source:
        for line in source:
            yield json.loads(line)


def verify_source(directory, split, manifest):
    entry = manifest['selection'][split] if directory == HELP else manifest['files'][split + '.jsonl.gz']
    path = directory / (entry.get('file') or split + '.jsonl.gz')
    if sha(path) != entry['sha256']:
        raise ValueError('source digest mismatch: ' + str(path))
    return path


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('refusing to overwrite output or staging area')
    spec = json.loads(SELECTION.read_text(encoding='utf8'))
    help_manifest = json.loads((HELP / 'manifest.json').read_text(encoding='utf8'))
    decision_manifest = json.loads((DECISION / 'manifest.json').read_text(encoding='utf8'))
    if help_manifest['status'] != 'bounded_exploratory_sft_observation_not_reviewed_training_release':
        raise ValueError('unexpected HelpSteer source status')
    if decision_manifest['status'] != 'unreviewed_keyword_routed_decision_candidates':
        raise ValueError('unexpected decision source status')
    if set(spec['examples']) != set(OPS) or any(len(spec['examples'][op]) != 4 for op in OPS):
        raise ValueError('pilot selection must contain 4 entries per function')
    help_train = verify_source(HELP, 'candidate_train', help_manifest)
    help_val = verify_source(HELP, 'candidate_validation', help_manifest)
    decision_train = verify_source(DECISION, 'candidate_train', decision_manifest)
    decision_val = verify_source(DECISION, 'candidate_validation', decision_manifest)
    help_rows = list(read_gzip(help_train))
    decision_rows = list(read_gzip(decision_train))
    val_help = list(read_gzip(help_val))
    val_decision = list(read_gzip(decision_val))
    val_help_groups = {r['context_group'] for r in val_help}
    val_help_prompts = {norm(r['prompt']) for r in val_help}
    val_decision_prompts = {norm(r['input']['original_user_request']) for r in val_decision}
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError('tokenizer must have an EOS token')
    rows = []
    for op in OPS:
        for item in spec['examples'][op]:
            if 'id' in item:
                found = [r for r in help_rows if r['sample_id'] == item['id']]
            else:
                found = [r for r in decision_rows if r['sample_id'].startswith(item['id_prefix'])]
            if len(found) != 1:
                raise ValueError('selection is missing or ambiguous: ' + repr(item))
            original = found[0]
            if 'id' in item:
                if original['operation'] != op or original['split'] != 'candidate_train':
                    raise ValueError('invalid HelpSteer split or function')
                if original['context_group'] in val_help_groups or norm(original['prompt']) in val_help_prompts:
                    raise ValueError('HelpSteer group or prompt overlaps source development')
                row = dict(original)
                del row['tokenized']
                row['pilot_review'] = item['review']
                row['pilot_source_group'] = original['context_group']
            else:
                if op != 'choose' or original['candidate_split'] != 'candidate_train':
                    raise ValueError('invalid decision source split or function')
                prompt = original['input']['original_user_request']
                target = original['reference']['original_response']
                group = original['source_group']
                row = {
                    'sample_id': original['sample_id'], 'source_sample_id': original['sample_id'],
                    'split': 'candidate_train', 'operation': op,
                    'context_group': 'pilot_source_group:' + group,
                    'source_dataset': original['source']['dataset_id'], 'source': original['source'],
                    'source_domain': 'not_labeled', 'source_language_field': original['language_field'],
                    'task_family': 'natural_decision_or_comparison_source_reference',
                    'target_provenance': {'kind': original['quality']['reference_origin']},
                    'selection_flags': {}, 'scope_flags': {},
                    'source_review_status': original['quality'], 'prompt': prompt, 'target': target,
                    'material_sha256': digest(prompt), 'pilot_review': item['review'],
                    'pilot_source_group': group, 'source_original_input': original['input'],
                    'source_original_reference': original['reference'],
                }
                pnorm = norm(prompt)
                if pnorm in val_decision_prompts or any(len(pnorm) >= 40 and pnorm in x for x in val_help_prompts):
                    raise ValueError('decision prompt overlaps source development by exact text')
            if not isinstance(row['prompt'], str) or not isinstance(row['target'], str):
                raise ValueError('prompt or target is not text')
            prompt_ids = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                         tokenize=True, add_generation_prompt=True, enable_thinking=False)
            target_ids = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
            if not 2 <= len(target_ids) <= 512 or len(prompt_ids) + len(target_ids) > 1536:
                raise ValueError('selected original text exceeds declared bounds: ' + row['sample_id'])
            row['tokenized'] = {'input_ids': prompt_ids + target_ids, 'prompt_length': len(prompt_ids)}
            rows.append(row)
    if len({r['sample_id'] for r in rows}) != len(rows) or len({r['context_group'] for r in rows}) != len(rows):
        raise ValueError('duplicate sample or source context group')
    decision_prompts = [norm(r['prompt']) for r in rows if r['operation'] == 'choose']
    help_prompts = [norm(r['prompt']) for r in rows if r['operation'] != 'choose']
    if any(len(d) >= 40 and d in h for d in decision_prompts for h in help_prompts):
        raise ValueError('exact decision request found in selected HelpSteer context')
    if any(len(d) >= 40 and d in h for d in val_decision_prompts for h in help_prompts):
        raise ValueError('source validation request found in selected HelpSteer context')
    rows.sort(key=lambda r: digest('natural-pilot-output-v1|' + r['sample_id']))
    STAGE.mkdir(parents=True)
    output = STAGE / 'candidate_train.jsonl.gz'
    with output.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf8', newline='\n') as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    with (STAGE / 'review_examples.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in rows:
            out.write(json.dumps({k: v for k, v in row.items() if k != 'tokenized'}, ensure_ascii=False) + '\n')
    counts = dict(Counter(r['operation'] for r in rows))
    tokens = [len(r['tokenized']['input_ids']) - r['tokenized']['prompt_length'] for r in rows]
    manifest = {
        'status': 'assistant_screened_small_capture_pilot_not_training_release',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'reviewer': spec['reviewer'], 'review_scope': spec['review_scope'],
        'selection_config_sha256': sha(SELECTION), 'script_sha256': sha(Path(__file__)),
        'source_manifest_sha256': {'helpsteer': sha(HELP / 'manifest.json'), 'decision': sha(DECISION / 'manifest.json')},
        'source_train_file_sha256': {'helpsteer': sha(help_train), 'decision': sha(decision_train)},
        'source_validation_request_file_sha256': {'helpsteer': sha(help_val), 'decision': sha(decision_val)},
        'tokenizer_json_sha256': sha(TOKENIZER / 'tokenizer.json'),
        'selection': {'candidate_train': {'file': output.name, 'sha256': sha(output), 'rows': len(rows),
                     'operations': counts, 'unique_context_groups': len(rows), 'target_tokens': sum(tokens),
                     'target_token_min': min(tokens), 'target_token_max': max(tokens)}},
        'review_examples_sha256': sha(STAGE / 'review_examples.jsonl'),
        'limitations': [
            'Capture-chain pilot only; 16 examples are not a dataset release or statistical estimate.',
            'Assistant-model review is not human review; output references may be incorrect, biased or incomplete.',
            'Source decision answers are third-party model generated, and human preference is not a correctness guarantee.',
            'Task, source, language and output format differ between functions; gradient comparisons are confounded.',
            'Development cross-checks cover source groups and normalized exact request substrings only, not paraphrases or translations.',
            'No project or source test references were read by this builder.',
        ],
    }
    (STAGE / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('PILOT_DATA_COMPLETE', json.dumps(manifest['selection'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
