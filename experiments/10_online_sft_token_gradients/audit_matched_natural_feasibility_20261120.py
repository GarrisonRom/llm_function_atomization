"""Audit candidate matched conversation views without changing their status.

This read-only inventory uses pre-existing heuristic filters and does not
establish that a target is correct, grounded, or ready for training.
"""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import importlib.util
import json
import statistics
import time

from transformers import AutoTokenizer

root = Path('/root/autodl-tmp/llm_function_atomization')
source = root / 'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_train.jsonl.gz'
prior = root / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
helper_path = root / 'scripts/prepare_function_process_sft_experiment_v0_2.py'
spec = importlib.util.spec_from_file_location('natural_filter', helper_path)
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
tokenizer = AutoTokenizer.from_pretrained(root / 'models/base/qwen3_1_7b', local_files_only=True)
ops = ('produce', 'judge', 'choose', 'change')
source_manifest = json.loads((source.parent / 'manifest.json').read_text(encoding='utf8'))
prior_manifest = json.loads((prior / 'manifest.json').read_text(encoding='utf8'))
if (source_manifest['status'] != 'exploratory_views_not_semantically_reviewed'
        or helper.sha_file(source) != source_manifest['files'][source.name]['sha256']):
    raise ValueError('source manifest status or source hash mismatch')
for split in ('candidate_train', 'candidate_validation'):
    path = prior / (split + '.jsonl.gz')
    if helper.sha_file(path) != prior_manifest['selection'][split]['sha256']:
        raise ValueError('prior-selection hash mismatch: ' + split)
print('PROVENANCE', json.dumps({
    'source': str(source.relative_to(root)),
    'source_sha256': source_manifest['files'][source.name]['sha256'],
    'prior_excluded': {split: prior_manifest['selection'][split]['sha256']
                       for split in ('candidate_train', 'candidate_validation')},
    'helper_sha256': helper.sha_file(helper_path),
    'tokenizer_json_sha256': helper.sha_file(root / 'models/base/qwen3_1_7b/tokenizer.json'),
    'selection': 'deterministic sample-id hash, first token-length-valid variant per operation',
    'status': 'read_only_candidate_audit_not_quality_reviewed'}, ensure_ascii=True), flush=True)
used = set()
for split in ('candidate_train', 'candidate_validation'):
    with gzip.open(prior / (split + '.jsonl.gz'), 'rt', encoding='utf8') as stream:
        for line in stream:
            used.add(json.loads(line)['context_group'])

def eligible(row):
    flags = row['selection_flags']; scope = row['scope_flags']; op = row['operation']
    if (row['context_group'] in used or op not in ops or row['source_domain'] not in ('general', 'multilingual')
            or not flags.get('has_selected_target') or not flags.get('preference_signs_agree', True)
            or scope.get('math_or_puzzle_cue_anywhere_in_context') or helper.exam_cue(row['input']['context'])):
        return False
    target = row.get('target')
    if not isinstance(target, str) or not 80 <= len(target) <= 800:
        return False
    if op == 'choose' and helper.comparison_reference_issue(target):
        return False
    if op in ('judge', 'choose') and row['source_domain'] == 'general' and helper.lexical_anchor_count(row) < 2:
        return False
    return True

started = time.monotonic(); masks = defaultdict(set)
with gzip.open(source, 'rt', encoding='utf8') as stream:
    for line in stream:
        row = json.loads(line)
        if eligible(row):
            masks[row['context_group']].add(row['operation'])
groups = {k for k, value in masks.items() if value == set(ops)}
print('PREFILTERED_GROUPS', len(groups), flush=True)
candidates = defaultdict(lambda: defaultdict(list))
with gzip.open(source, 'rt', encoding='utf8') as stream:
    for line in stream:
        row = json.loads(line)
        if row['context_group'] in groups and eligible(row):
            candidates[row['context_group']][row['operation']].append(row)
complete = []; rejected = Counter(); domains = Counter(); languages = Counter()
for group in sorted(groups):
    chosen = []
    for op in ops:
        variants = sorted(candidates[group][op], key=lambda r: hashlib.sha256(('natural-v1|' + r['sample_id']).encode()).hexdigest())
        selected = None
        for row in variants:
            prompt = helper.render(row)
            if len(prompt) > 5200:
                continue
            prompt_ids = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False)
            target_ids = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
            if 24 <= len(target_ids) <= 128 and len(prompt_ids) + len(target_ids) <= 1024:
                selected = (row, len(prompt_ids), len(target_ids))
                break
        if selected is None:
            rejected[op] += 1
            break
        chosen.append(selected)
    if len(chosen) != len(ops):
        continue
    contexts = [json.dumps(row['input']['context'], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                for row, _, _ in chosen]
    if len(set(contexts)) != 1:
        raise ValueError('group has non-identical contexts')
    group_domains = {row['source_domain'] for row, _, _ in chosen}
    if len(group_domains) != 1:
        rejected['mixed_source_domain'] += 1
        continue
    domains[next(iter(group_domains))] += 1
    languages[str(chosen[0][0]['source_language_field'])] += 1
    complete.append({'group':group, 'target_tokens':sum(n for _,_,n in chosen),
                     'rows':[{'operation':r['operation'], 'sample_id':r['sample_id'],
                              'prompt_tokens':p, 'target_tokens':n} for r,p,n in chosen]})
tokens = [row['target_tokens'] for row in complete]
print('FEASIBILITY', json.dumps({'eligible_groups':len(complete), 'rows':len(complete)*4,
    'domains':dict(domains), 'unverified_language_field':dict(languages),
    'failed_at_first_operation':dict(rejected), 'target_tokens_total':sum(tokens),
    'target_tokens_group_median':statistics.median(tokens) if tokens else None,
    'raw_token_gradients_gib':sum(tokens)*1605632*4/1024**3,
    'sample_groups':complete[:5], 'elapsed_seconds':round(time.monotonic()-started,1),
    'limitations':['automatic filters do not verify reasoning or evidence', 'lexical math screening can miss math',
                   'original answer and source remain unaudited', 'same conversation does not guarantee same candidate',
                   'this audits one source, no cross-source classification', 'excluded prior v0.6 groups']}, ensure_ascii=True), flush=True)


def normalize(text):
    return ' '.join(text.split()) if isinstance(text, str) else ''


alignment = Counter()
alignment_possible = Counter()
quality_flags = Counter()
examples = []
for item in complete:
    group = item['group']
    picked = {}
    for ref in item['rows']:
        op = ref['operation']
        picked[op] = next(row for row in candidates[group][op] if row['sample_id'] == ref['sample_id'])
    produce, judge, choose, change = (picked[op] for op in ops)
    candidate_texts = [normalize(x['text']) for x in choose['input']['candidates']]
    produced = normalize(produce['target'])
    judged = normalize(judge['input']['response'])
    edited = normalize(change['input']['original_response'])
    alignment['produce_in_choose'] += int(produced in candidate_texts)
    alignment['judge_in_choose'] += int(judged in candidate_texts)
    alignment['change_original_in_choose'] += int(edited in candidate_texts)
    alignment['judge_equals_change_original'] += int(judged == edited)
    alignment['all_refer_to_same_candidate'] += int(produced == judged == edited and produced in candidate_texts)
    valid = defaultdict(list)
    for op in ops:
        for row in candidates[group][op]:
            prompt = helper.render(row)
            if len(prompt) > 5200:
                continue
            prompt_ids = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False)
            target_ids = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
            if 24 <= len(target_ids) <= 128 and len(prompt_ids) + len(target_ids) <= 1024:
                valid[op].append(row)
    produced_set = {normalize(x['target']) for x in valid['produce']}
    judged_set = {normalize(x['input']['response']) for x in valid['judge']}
    edited_set = {normalize(x['input']['original_response']) for x in valid['change']}
    choose_set = {normalize(c['text']) for x in valid['choose'] for c in x['input']['candidates']}
    alignment_possible['all_refer_to_same_candidate_with_valid_variants'] += int(bool(produced_set & judged_set & edited_set & choose_set))
    alignment_possible['judge_and_change_same_candidate_with_valid_variants'] += int(bool(judged_set & edited_set))
    encoded_rows = json.dumps(picked, ensure_ascii=False)
    quality_flags['selected_group_has_replacement_or_control_char'] += int(any(
        ch == '\ufffd' or 0x80 <= ord(ch) <= 0x9f for ch in encoded_rows))
    examples.append({
        'group': group,
        'selected_sample_ids': {op: picked[op]['sample_id'] for op in ops},
        'selected_token_lengths': {r['operation']: {'prompt': r['prompt_tokens'], 'target_including_eos': r['target_tokens']}
                                   for r in item['rows']},
        'language_field': produce['source_language_field'],
        'conversation': produce['input']['context'],
        'produce_target': produce['target'],
        'judge_input_response': judge['input']['response'],
        'judge_target': judge['target'],
        'choose_input_candidates': choose['input']['candidates'],
        'choose_target': choose['target'],
        'change_input_original': change['input']['original_response'],
        'change_feedback': change['input']['individual_feedback_original'],
        'change_target': change['target'],
    })
print('EXACT_TEXT_ALIGNMENT', json.dumps(dict(alignment), ensure_ascii=True), flush=True)
print('POSSIBLE_EXACT_TEXT_ALIGNMENT', json.dumps(dict(alignment_possible), ensure_ascii=True), flush=True)
print('AUTOMATIC_QUALITY_FLAGS', json.dumps(dict(quality_flags), ensure_ascii=True), flush=True)
for example in examples:
    print('REVIEW_EXAMPLE', json.dumps(example, ensure_ascii=True), flush=True)
