#!/usr/bin/env python3
"""Prepare a bounded, reproducible natural-task SFT observation sample.

The complete candidate pool remains separate. This script does not generate
answers, run a model, review semantic quality, or read a final test set.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import heapq
import json
import re

from transformers import AutoTokenizer

ROOT = Path.cwd()
SOURCE = ROOT / 'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review'
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
STAGE = DEST.with_name(DEST.name + '.partial')
TOKENIZER = ROOT / 'models/base/qwen3_1_7b'
SEED = 'natural-sft-trajectory-selection-20261119-v0.2'
OPS = ('produce', 'judge', 'choose', 'change')
QUOTA = {'candidate_train': {'general': 192, 'multilingual': 64},
         'candidate_validation': {'general': 24, 'multilingual': 8}}
MAX_TOTAL = 1024
MIN_TARGET = 24
MAX_TARGET = 128
QUIZ = re.compile(r'(?i)\b(?:multiple[ -]choice|which of the following|correct (?:answer|option)|exam question|quiz question|reading comprehension)\b|选择题|考试题|根据.{0,20}(?:选出|选择).*正确')
OPTION = re.compile(r'(?im)(?:^|\s)([a-dＡ-Ｄ])[.．、:：)）]')
QUESTION = re.compile(r'(?i)\b(?:which|what|select|answer|question)\b|什么|哪[个种些项]|选择|选出|阅读|原文|描述了')
REFERENCE = re.compile(r'(?i)@?response\s*([12])\b')
GENERIC = set('about above according across after again against also answer because been before being both can clearly complete completely context correct could details directly does each effective following from good helpful however into its just like make more most much need only other overall perfectly provided provides relevant request response same should since some such than that their them there these they this those very well were what when which while with would your'.split())


def exam_cue(context):
    if any(QUIZ.search(m['content']) for m in context):
        return True
    last = context[-1]['content']
    return len({m.group(1).upper() for m in OPTION.finditer(last)}) >= 3 and bool(QUESTION.search(last))


def comparison_reference_issue(reason):
    matches = list(REFERENCE.finditer(reason))
    if {m.group(1) for m in matches} != {'1', '2'}:
        return 'not_both_responses_named'
    for m in re.finditer(r'(?i)\bwhile\s+@?response\s*([12])\b', reason):
        earlier = [x.group(1) for x in matches if x.end() <= m.start()]
        if earlier and earlier[-1] == m.group(1):
            return 'same_response_on_both_sides_of_while'
    return None


def lexical_anchor_count(row):
    target = row['target'].lower()
    prompt_parts = [m['content'] for m in row['input']['context']]
    if row['operation'] == 'judge':
        prompt_parts.append(row['input']['response'])
    else:
        prompt_parts.extend(c['text'] for c in row['input']['candidates'])
    terms = set(re.findall(r'(?i)\b[a-z]{4,}\b', ' '.join(prompt_parts).lower())) - GENERIC
    reason_terms = set(re.findall(r'(?i)\b[a-z]{4,}\b', target)) - GENERIC
    return len(terms & reason_terms)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(*values):
    return hashlib.sha256('|'.join(map(str, values)).encode('utf8')).hexdigest()


def render(row):
    inp = row['input']
    conversation = '\n\n'.join('[' + m['role'] + ']\n' + m['content'] for m in inp['context'])
    op = row['operation']
    if op == 'produce':
        return 'Respond to the final user message in the following conversation.\n\nConversation:\n' + conversation
    if op == 'judge':
        return ('Assess the quality of the response to the conversation and explain your assessment.\n\nConversation:\n'
                + conversation + '\n\nResponse to assess:\n' + inp['response'])
    if op == 'choose':
        return ('Compare the two responses to the conversation and explain which you prefer.\n\nConversation:\n'
                + conversation + '\n\n' + '\n\n'.join(c['source_label'] + ':\n' + c['text'] for c in inp['candidates']))
    if op == 'change':
        feedback = '\n\n'.join(text for text in inp['individual_feedback_original'] if isinstance(text, str) and text.strip())
        return ('Revise the response to the conversation using the feedback.\n\nConversation:\n'
                + conversation + '\n\nOriginal response:\n' + inp['original_response'] + '\n\nFeedback:\n' + feedback)
    raise ValueError('unexpected operation')


def select_split(split, manifest, tokenizer):
    path = SOURCE / (split + '.jsonl.gz')
    if sha_file(path) != manifest['files'][path.name]['sha256']:
        raise ValueError('candidate view hash mismatch: ' + split)
    pools = defaultdict(list)
    stats = Counter()
    with gzip.open(path, 'rt', encoding='utf8') as source:
        for line in source:
            row = json.loads(line)
            op, domain = row['operation'], row['source_domain']
            stats['seen/' + op] += 1
            flags, scope = row['selection_flags'], row['scope_flags']
            if (row['candidate_split'] != split or op not in OPS or domain not in QUOTA[split]
                    or not flags['has_selected_target'] or not flags.get('preference_signs_agree', True)
                    or scope['math_or_puzzle_cue_anywhere_in_context']):
                stats['rejected_scope_or_target/' + op] += 1
                continue
            if exam_cue(row['input']['context']):
                stats['rejected_exam_cue/' + op] += 1
                continue
            if op == 'choose':
                issue = comparison_reference_issue(row['target'])
                if issue:
                    stats['rejected_comparison_reason/' + issue] += 1
                    continue
            if op in ('judge', 'choose') and domain == 'general' and lexical_anchor_count(row) < 2:
                stats['rejected_weak_lexical_anchor/' + op] += 1
                continue
            target = row.get('target')
            if not isinstance(target, str) or not 80 <= len(target) <= 800:
                stats['rejected_target_chars/' + op] += 1
                continue
            prompt = render(row)
            if len(prompt) > 5200:
                stats['rejected_prompt_chars/' + op] += 1
                continue
            key = int(digest(SEED, split, op, row['sample_id']), 16)
            cap = QUOTA[split][domain] * 8
            item = (-key, row['sample_id'], row, prompt)
            heap = pools[(op, domain)]
            if len(heap) < cap:
                heapq.heappush(heap, item)
            elif key < -heap[0][0]:
                heapq.heapreplace(heap, item)
            stats['eligible_prefilter/' + op + '/' + domain] += 1

    # No group is reused across any functional category in this observation
    # sample. Source groups already cannot cross candidate train/validation.
    seen_groups = set()
    selected = defaultdict(list)
    for domain in ('multilingual', 'general'):
        candidates = {}
        offsets = {}
        for op in OPS:
            entries = sorted(pools[(op, domain)], key=lambda x: -x[0])
            candidates[op] = entries
            offsets[op] = 0
        needed = QUOTA[split][domain]
        for _ in range(needed):
            for op in OPS:
                found = False
                while offsets[op] < len(candidates[op]):
                    _, _, row, prompt = candidates[op][offsets[op]]
                    offsets[op] += 1
                    if row['context_group'] in seen_groups:
                        stats['rejected_repeated_context/' + op] += 1
                        continue
                    prompt_ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                               tokenize=True, add_generation_prompt=True,
                                                               enable_thinking=False)
                    target_ids = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
                    if not MIN_TARGET <= len(target_ids) <= MAX_TARGET or len(prompt_ids) + len(target_ids) > MAX_TOTAL:
                        stats['rejected_token_length/' + op + '/' + domain] += 1
                        continue
                    context = row['input']['context']
                    selected[(op, domain)].append({
                        'sample_id': row['sample_id'], 'source_sample_id': row['source_sample_id'],
                        'split': split, 'operation': op, 'context_group': row['context_group'],
                        'source_dataset': row['source']['dataset_id'], 'source': row['source'],
                        'source_domain': domain, 'source_language_field': row['source_language_field'],
                        'task_family': row['subtask'], 'target_provenance': row['target_provenance'],
                        'selection_flags': row['selection_flags'], 'scope_flags': row['scope_flags'],
                        'source_review_status': row['review'], 'prompt': prompt, 'target': row['target'],
                        'material_sha256': digest(json.dumps(context, ensure_ascii=False, sort_keys=True)),
                        'tokenized': {'input_ids': prompt_ids + target_ids, 'prompt_length': len(prompt_ids)},
                    })
                    seen_groups.add(row['context_group'])
                    found = True
                    break
                if not found:
                    raise RuntimeError('insufficient eligible unique samples for ' + split + '/' + op + '/' + domain
                                       + '; selected=' + str(len(selected[(op, domain)])))
    rows = [item for op in OPS for domain in ('general', 'multilingual') for item in selected[(op, domain)]]
    rows.sort(key=lambda r: digest(SEED, 'output', split, r['sample_id']))
    return rows, stats


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('refusing to overwrite study sample or staging directory')
    manifest_path = SOURCE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest.get('status') != 'exploratory_views_not_semantically_reviewed':
        raise ValueError('unexpected source manifest status')
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError('tokenizer has no EOS')
    STAGE.mkdir(parents=True)
    info, all_groups = {}, {}
    for split in QUOTA:
        rows, counts = select_split(split, manifest, tokenizer)
        for row in rows:
            group = row['context_group']
            if group in all_groups:
                raise ValueError('selected group repeated or crosses splits')
            all_groups[group] = split
        dest = STAGE / (split + '.jsonl.gz')
        with gzip.open(dest, 'wt', encoding='utf8', newline='\n') as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        review = sorted(rows, key=lambda r: digest(SEED, 'review', r['sample_id']))
        per_op = Counter()
        with (STAGE / (split + '_review_examples.jsonl')).open('x', encoding='utf8') as out:
            for row in review:
                op = row['operation']
                if per_op[op] >= 3:
                    continue
                example = {k: v for k, v in row.items() if k != 'tokenized'}
                example['review_note'] = 'Unreviewed source reference; selected automatically.'
                out.write(json.dumps(example, ensure_ascii=False) + '\n')
                per_op[op] += 1
        counts_by_op = Counter(row['operation'] for row in rows)
        target_tokens = [len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length'] for row in rows]
        info[split] = {'file': dest.name, 'sha256': sha_file(dest), 'rows': len(rows),
                       'operations': dict(counts_by_op), 'unique_context_groups': len(rows),
                       'source_domains': dict(Counter(row['source_domain'] for row in rows)),
                       'source_language_field': dict(Counter(str(row['source_language_field']) for row in rows)),
                       'target_token_count': sum(target_tokens),
                       'target_token_min': min(target_tokens), 'target_token_max': max(target_tokens),
                       'selection_counts': dict(counts)}
        print('SELECTED', split, json.dumps(info[split], ensure_ascii=False), flush=True)
    result = {'status': 'bounded_exploratory_sft_observation_not_reviewed_training_release',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
              'source_manifest_sha256': sha_file(manifest_path), 'tokenizer': str(TOKENIZER.relative_to(ROOT)),
              'tokenizer_json_sha256': sha_file(TOKENIZER / 'tokenizer.json'),
              'prepare_script_sha256': sha_file(Path(__file__)),
              'max_total_tokens': MAX_TOTAL, 'target_token_bounds_including_eos': [MIN_TARGET, MAX_TARGET],
              'selection': info, 'split_group_overlap': 0,
              'limitations': ['This is a resource-bounded observation subset, not the full candidate pool.',
                  'Semantics, references, licenses, and math and examination exclusions need independent review.',
                  'The English lexical-overlap and response-number heuristics are imperfect screening cues, not evidence verification; multilingual records do not use the lexical filter.',
                  'Source preferred responses may be wrong; feedback and edit references may contain errors or bias.',
                  'The selected Choose task compares two responses and does not cover multi-plan decisions.',
                  'Source domains and source language fields are not verified reference language labels.',
                  'Each functional category receives a different prompt and target: function, task and format remain confounded.',
                  'Validation is a development split, not an untouched final test.']}
    (STAGE / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('STUDY_SAMPLE_COMPLETE', len(all_groups), flush=True)


if __name__ == '__main__':
    main()
