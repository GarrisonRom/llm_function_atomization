#!/usr/bin/env python3
"""Build every eligible matched four-operation group from the frozen corpus.

The generated records are candidate data: rule checks do not certify semantic
correctness, source licences or model performance. Final references are reserved.
"""
from __future__ import annotations

import collections
import datetime as dt
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/data/function_gradient_matched_v1_1.json'
for dependency in (ROOT / '.deps/pyarrow',):
    if dependency.exists():
        sys.path.insert(0, str(dependency))
import pyarrow as pa
import pyarrow.parquet as pq
import safe_code_verifier_v0_10 as safe_code

OPS = ('produce', 'judge', 'choose', 'change')
SPAN = pa.struct([('field', pa.string()), ('start', pa.int32()), ('end', pa.int32()),
                  ('role', pa.string()), ('method', pa.string())])
SCHEMA = pa.schema([
    ('sample_id', pa.string()), ('pair_id', pa.string()), ('parent_sample_id', pa.string()),
    ('parent_version', pa.string()), ('split', pa.string()), ('operation', pa.string()),
    ('task_family', pa.string()), ('task_variant', pa.string()), ('instruction_variant', pa.int16()),
    ('domain', pa.string()), ('language', pa.string()), ('instruction_language', pa.string()),
    ('source_dataset', pa.string()), ('source_revision', pa.string()), ('source_url', pa.string()),
    ('source_file', pa.string()), ('source_record_id', pa.string()), ('source_license', pa.string()),
    ('source_rights_review', pa.string()), ('source_metadata_json', pa.large_string()),
    ('group_keys', pa.list_(pa.string())), ('material_sha256', pa.string()),
    ('prompt', pa.large_string()), ('target', pa.large_string()),
    ('input_spans', pa.list_(SPAN)), ('output_spans', pa.list_(SPAN)),
    ('reference_json', pa.large_string()), ('verifier_json', pa.large_string()),
    ('quality_json', pa.large_string()), ('review_status', pa.string()),
    ('derivation_json', pa.large_string()),
])

PROMPTS = {
    'en': {
        'qa': {
            'produce': ['Answer the question from the passage with an exact answer span.',
                        'Read the passage and give a source-supported answer span to the question.',
                        'Find the text in the passage that answers the question.'],
            'judge': ['Check whether the proposed quote occurs exactly, character for character, in the passage.',
                      'Judge whether the proposed string is present verbatim in the passage.',
                      'Does the supplied passage contain the proposed quote exactly?'],
            'choose': ['Choose the candidate that occurs exactly, character for character, in the passage.',
                       'Select the candidate present verbatim in the passage.',
                       'Compare both candidates with the passage and select the exact quote.'],
            'change': ['Correct the draft using an exact answer span from the passage.',
                       'Replace the draft with an answer supported by the passage, copied exactly.',
                       'Edit the draft so it answers the question using an exact span in the passage.']},
        'mcq': {
            'produce': ['Answer the question by writing the full text of its best option.',
                        'Give the best answer in words, using the candidate texts.',
                        'Respond with the complete content of the best answer.'],
            'judge': ['Judge whether the proposed option is the best answer to the question.',
                      'Check the proposed answer against the question and candidates.',
                      'Is the proposed candidate the best answer?'],
            'choose': ['Choose the best option for the question.', 'Select the best answer from the candidates.',
                       'Find the most appropriate candidate for the question.'],
            'change': ['Correct the proposed option using the question and candidates.',
                       'Replace the draft choice with the best answer to the question.',
                       'Fix the draft answer by selecting the most appropriate option.']},
        'table': {
            'produce': ['Summarize the recorded candidate fields in the supplied order.', 'Write the candidates and their recorded fields as a concise factual summary.'],
            'judge': ['Check each proposed field value against the table; null means unknown. Give a verdict, evidence and reason for each claim.',
                      'Judge each proposed candidate-field value using the table. Cite the value and explain each verdict.'],
            'choose': ['Apply every limit and choose the lowest-cost eligible candidate; abstain if a potentially eligible candidate has missing data or if none qualifies.',
                       'Assess all constraints, then select the least expensive eligible candidate or abstain when data are insufficient or no candidate qualifies.'],
            'change': ['Replace the specified field value in the draft with the recorded table value. Preserve all other characters.',
                       'Correct only the marked field value in the draft using the table; preserve the remainder exactly.']},
        'code': {
            'produce': ['Write a Python function that meets the specification.', 'Implement the requested Python function using the public examples.'],
            'judge': ['Check the proposed implementation against every supplied test using the restricted Python verifier.', 'Run the supplied cases with the restricted interpreter and report pass or fail.'],
            'choose': ['Select the implementation that passes every supplied case under the restricted Python verifier.', 'Use the restricted interpreter to choose the implementation passing all supplied tests.'],
            'change': ['Repair the supplied Python function to meet the specification.', 'Modify the buggy function to satisfy the specification and supplied examples.']},
        'edit': {
            'produce': ['Copy the exact target string from the passage.', 'Extract the designated string exactly as it appears in the passage.'],
            'judge': ['Judge whether the proposed exact replacement matches the requested replacement.', 'Compare the proposed replacement with the specified replacement string.'],
            'choose': ['Choose the replacement that exactly matches the requested string.', 'Select the candidate identical to the specified replacement.'],
            'change': ['Replace the unique designated string once; preserve every other character.', 'Make the requested exact replacement and keep all other text unchanged.']},
    },
    'zh': {
        'mcq': {
            'produce': ['根据候选项回答问题，完整写出最佳答案的内容。', '请写出最合适选项的完整内容。'],
            'judge': ['判断所给候选项是否为该题的最佳答案。', '核对给出的选项是否符合题意。'],
            'choose': ['从候选项中选择最合适的答案。', '请选择这道题的最佳选项。'],
            'change': ['根据题目和候选项纠正草稿答案。', '将草稿中的选项改为最合适的答案。']},
        'edit': {
            'produce': ['从材料中逐字提取指定字符串。', '原样复制材料中的指定字符串。'],
            'judge': ['核对建议的替换字符串是否与指定字符串完全相同。', '比较建议替换值与指定替换值是否逐字一致。'],
            'choose': ['选择与指定替换字符串完全相同的候选项。', '从候选项中选出与指定替换值逐字一致的一项。'],
            'change': ['将原文中唯一的指定字符串替换一次，其他字符全部保留。', '按指定值完成一次逐字替换，保持其余原文不变。']},
    },
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stable(*values):
    return hashlib.sha256('|'.join(map(str, values)).encode('utf8')).hexdigest()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def rendered(*items):
    text = ''
    spans = []
    for role, part in items:
        if not isinstance(part, str):
            raise ValueError('rendered part is not text')
        start = len(text)
        text += part
        if part:
            spans.append({'field': '', 'start': start, 'end': len(text), 'role': role,
                          'method': 'builder_character_offsets'})
    return text, spans


def instruction(cfg, family, operation, sample_id, language='en'):
    language = language if language in PROMPTS and family in PROMPTS[language] else 'en'
    options = PROMPTS[language][family][operation]
    index = int(stable(cfg['seed'], family, operation, sample_id)[:8], 16) % len(options)
    return options[index], index, language


def target_json(items):
    parts = [('output_format', '{')]
    expected = {}
    for index, (key, value, role) in enumerate(items):
        if key in expected or not isinstance(value, str):
            raise ValueError('invalid output field')
        expected[key] = value
        prefix = (', ' if index else '') + json.dumps(key) + ': '
        encoded = json.dumps(value, ensure_ascii=False)
        parts.extend([('output_format', prefix + '"'), (role, encoded[1:-1]), ('output_format', '"')])
    parts.append(('output_format', '}'))
    text, spans = rendered(*parts)
    if json.loads(text) != expected:
        raise ValueError('target serialization mismatch')
    return text, spans


def distinct_wrong(value, forbidden, seed):
    if not isinstance(value, str) or not value:
        return None
    text = forbidden[0] if forbidden else ''
    positions = [i for i, c in enumerate(value) if c.isalnum()]
    if not positions:
        return None
    offset = int(stable(seed, 'character_position')[:8], 16) % len(positions)
    positions = (positions[offset:] + positions[:offset])[:12]
    pool = list(dict.fromkeys(value + text[:2000] + 'abcdefghijklmnopqrstuvwxyz0123456789'))
    for i in positions:
        original = value[i]
        category = unicodedata.category(original)
        script = unicodedata.name(original, '').split(' ')[0]
        alternatives = [c for c in pool if c != original and unicodedata.category(c) == category
                        and unicodedata.name(c, '').split(' ')[0] == script]
        for replacement in alternatives[:40]:
            candidate = value[:i] + replacement + value[i + 1:]
            if all(candidate != s and candidate not in s for s in forbidden if isinstance(s, str)):
                return candidate
    return None


def source_fields(row):
    source = row.get('source') or {}
    return {
        'source_dataset': str(source.get('dataset_id') or 'unknown'),
        'source_revision': str(source.get('revision') or 'unknown'),
        'source_url': source.get('source_url'), 'source_file': source.get('source_file'),
        'source_record_id': str(source.get('record_id') or row['sample_id']),
        'source_license': str(source.get('declared_license') or 'unknown'),
        'source_rights_review': str(source.get('rights_review') or 'not_reviewed'),
        'source_metadata_json': compact(source),
    }


def output_row(parent, cfg, operation, family, prompt, input_spans, target, output_spans,
               reference, verifier, variant, instruction_variant, instruction_language, material):
    pair_id = 'fgm-' + cfg['version'] + ':' + stable(parent['_version'], parent['sample_id'])[:24]
    for span in input_spans:
        span['field'] = 'prompt'
    for span in output_spans:
        span['field'] = 'target'
    return {
        'sample_id': pair_id + ':' + operation, 'pair_id': pair_id,
        'parent_sample_id': parent['sample_id'], 'parent_version': parent['_version'],
        'split': parent['candidate_split'], 'operation': operation, 'task_family': family,
        'task_variant': variant, 'instruction_variant': instruction_variant,
        'domain': str(parent.get('domain') or 'unknown'),
        'language': str(parent.get('language') or 'und'), 'instruction_language': instruction_language,
        **source_fields(parent), 'group_keys': parent['group_keys'],
        'material_sha256': hashlib.sha256(material.encode('utf8')).hexdigest(),
        'prompt': prompt, 'target': target, 'input_spans': input_spans, 'output_spans': output_spans,
        'reference_json': compact(reference), 'verifier_json': compact(verifier),
        'quality_json': compact({'parent_quality': parent.get('quality'),
                                 'derived_status': 'rule_checked_not_human_reviewed'}),
        'review_status': 'unreviewed',
        'derivation_json': compact({'builder': 'function_gradient_matched_' + cfg['version'], 'family': family,
                                     'variant': variant, 'parent_function': parent['function_id'],
                                     'evidence_not_invented': True}),
    }


def make_prompt(cfg, parent, family, operation, pieces, language='en'):
    directive, index, used_language = instruction(cfg, family, operation, parent['sample_id'], language)
    contracts = {
        'qa': {'produce': 'Return only the answer text.',
               'judge': 'Return JSON string fields verdict and evidence. For an exact occurrence use verdict present and copy the quote as evidence; otherwise use verdict absent and evidence "not present in passage".',
               'choose': 'Return JSON with string fields choice (candidate ID) and answer (the exact quote).',
               'change': 'Return only the corrected answer text.'},
        'mcq': {'produce': 'Return only the text of the best option.',
                'judge': 'Return JSON with string fields verdict (correct or incorrect) and answer_id (best candidate ID).',
                'choose': 'Return JSON with string fields choice (best candidate ID) and answer (the option text).',
                'change': 'Return JSON with string fields choice (corrected candidate ID) and answer (the option text).'},
        'table': {'produce': 'Output each candidate on its own line as ID: field=value; field=value; field=value, with the fields in their listed order.',
                  'judge': 'For each claim output one line as ID | conclusion: LABEL | evidence: CANDIDATE.FIELD=VALUE | reason: EXPLANATION.',
                  'choose': 'For cost ties choose the lowest candidate ID. Return JSON string fields decision, reason, and assessments. Use reason insufficient_data, no_eligible_candidate, or lowest_cost_eligible_then_id. Format assessments as ID=status separated by semicolons in table order, with status eligible, ineligible, or unknown. Use ABSTAIN for no decision.',
                  'change': 'Return only the corrected draft.'},
        'code': {'produce': 'Return only the complete function named solve.',
                 'judge': 'Return JSON string fields verdict and evidence. For a failure set evidence to a JSON-encoded object containing args, expected and actual for the first failed case. If all pass, use the evidence text N/N supplied cases passed.',
                 'choose': 'Return JSON with string field choice containing the candidate ID.',
                 'change': 'Return only the complete corrected function named solve.'},
        'edit': {'produce': 'Return only the exact target string. 只输出指定字符串。',
                 'judge': 'Return JSON string fields verdict (match or mismatch) and reference. 用 JSON 返回 verdict 和 reference。',
                 'choose': 'Return JSON string fields choice (candidate ID) and replacement. 用 JSON 返回 choice 和 replacement。',
                 'change': 'Return only the edited passage. 只输出修改后的全文。'},
    }
    if used_language == 'zh' and family == 'mcq':
        contracts['mcq'] = {
            'produce': '只返回最佳选项的完整内容。',
            'judge': '返回 JSON 字符串字段 verdict（正确填 correct，错误填 incorrect）和 answer_id（最佳选项编号）。',
            'choose': '返回 JSON 字符串字段 choice（最佳选项编号）和 answer（选项全文）。',
            'change': '返回 JSON 字符串字段 choice（修正后的选项编号）和 answer（选项全文）。',
        }
    prompt, spans = rendered(('task_instruction', directive + ' ' + contracts[family][operation] + '\n'), *pieces)
    return prompt, spans, index, used_language


def build_qa(row, cfg):
    inp, ref = row['input'], row['reference']
    passage, question, answer = inp.get('passage'), inp.get('question'), ref.get('output_text')
    if not all(isinstance(v, str) and v.strip() for v in (passage, question, answer)):
        return None, 'missing_passage_question_or_answer'
    source_spans = ref.get('acceptable_source_spans') or []
    if not any(s.get('text') == answer for s in source_spans if isinstance(s, dict)):
        return None, 'answer_not_source_annotated_span'
    if answer not in passage:
        return None, 'answer_not_in_passage'
    wrong = distinct_wrong(answer, [passage, answer], row['sample_id'])
    if not wrong:
        return None, 'cannot_construct_distinct_exact_negative'
    answer_pos = passage.find(answer)
    material = passage
    common = [('material', 'Passage:\n' + passage + '\n'), ('question', 'Question: ' + question + '\n')]
    swap = int(stable(cfg['seed'], 'qa_label', row['sample_id'])[:8], 16) % 2
    proposed = answer if swap == 0 else wrong
    candidates = [('A', answer), ('B', wrong)] if swap == 0 else [('A', wrong), ('B', answer)]
    answer_id = next(k for k, v in candidates if v == answer)
    output = []
    for op in OPS:
        pieces = list(common)
        if op == 'judge':
            pieces.append(('candidate_response', 'Proposed answer: ' + proposed + '\n'))
            present = proposed in passage
            target, spans = target_json([('verdict', 'present' if present else 'absent', 'conclusion'),
                                         ('evidence', proposed if present else 'not present in passage', 'evidence')])
            verifier = {'type': 'literal_substring_check', 'proposed': proposed, 'present': present,
                        'first_start_char': passage.find(proposed) if present else None}
        elif op == 'choose':
            pieces.append(('candidates', ''.join(k + ': ' + v + '\n' for k, v in candidates)))
            target, spans = target_json([('choice', answer_id, 'decision'), ('answer', answer, 'evidence')])
            verifier = {'type': 'literal_substring_choice', 'candidates': candidates, 'accepted': answer}
        elif op == 'change':
            pieces.append(('draft', 'Draft answer: ' + wrong + '\n'))
            target, spans = rendered(('modified_content', answer))
            verifier = {'type': 'exact_reference_replacement', 'draft': wrong, 'accepted': answer}
        else:
            target, spans = rendered(('answer', answer))
            verifier = {'type': 'source_answer_span', 'acceptable_source_spans': source_spans,
                        'located_first_start_char': answer_pos, 'expected': answer}
        prompt, inputs, variant, instr_lang = make_prompt(cfg, row, 'qa', op, pieces)
        output.append(output_row(row, cfg, op, 'reading_qa_exact_control', prompt, inputs, target, spans,
                                 {'answer': answer, 'source_annotated_spans': source_spans}, verifier,
                                 'source_answer_and_character_mutation', variant, instr_lang, material))
    return output, None


def build_mcq(row, cfg):
    inp, ref = row['input'], row['reference']
    question, candidates, correct = inp.get('question'), inp.get('candidates'), ref.get('answer_id')
    if not isinstance(question, str) or not question.strip() or not isinstance(candidates, list):
        return None, 'missing_question_or_candidates'
    if not all(isinstance(c, dict) and isinstance(c.get('id'), str) and isinstance(c.get('text'), str)
               and c['id'].strip() and c['text'].strip() for c in candidates):
        return None, 'invalid_candidate'
    ids = [c['id'] for c in candidates]
    texts = [re.sub(r'\s+', ' ', c['text']).strip().casefold() for c in candidates]
    if len(candidates) < 2 or len(ids) != len(set(ids)) or len(texts) != len(set(texts)) or correct not in ids:
        return None, 'duplicate_or_missing_mcq_label'
    good = next(c for c in candidates if c['id'] == correct)
    wrongs = [c for c in candidates if c['id'] != correct]
    choice_hash = int(stable(cfg['seed'], 'mcq', row['sample_id'])[:16], 16)
    wrong = wrongs[choice_hash % len(wrongs)]
    proposed = good if (choice_hash >> 9) % 2 == 0 else wrong
    material = question + '\n' + '\n'.join(c['id'] + ': ' + c['text'] for c in candidates)
    zh = row.get('language') == 'zh'
    labels = ({'question': '题目', 'candidates': '候选项', 'proposed': '待核对', 'draft': '草稿'} if zh else
              {'question': 'Question', 'candidates': 'Candidates', 'proposed': 'Proposed', 'draft': 'Draft'})
    common = [('question', labels['question'] + ': ' + question + '\n'),
              ('candidates', labels['candidates'] + ':\n' + '\n'.join(c['id'] + ': ' + c['text'] for c in candidates) + '\n')]
    result = []
    for op in OPS:
        pieces = list(common)
        if op == 'produce':
            target, spans = rendered(('answer', good['text']))
        elif op == 'judge':
            pieces += [('candidate_response', labels['proposed'] + ': ' + proposed['id'] + ': ' + proposed['text'] + '\n')]
            target, spans = target_json([('verdict', 'correct' if proposed['id'] == correct else 'incorrect', 'conclusion'),
                                         ('answer_id', correct, 'answer')])
        elif op == 'choose':
            target, spans = target_json([('choice', correct, 'decision'), ('answer', good['text'], 'answer')])
        else:
            pieces += [('draft', labels['draft'] + ': ' + wrong['id'] + ': ' + wrong['text'] + '\n')]
            target, spans = target_json([('choice', correct, 'modified_content'), ('answer', good['text'], 'modified_content')])
        prompt, inputs, variant, lang = make_prompt(cfg, row, 'mcq', op, pieces,
                                                    'zh' if row.get('language') == 'zh' else 'en')
        verifier = {'type': 'upstream_mcq_answer_key_not_independent_verification',
                    'source_answer_id': correct, 'source_distractor_id': wrong['id'],
                    'proposed_id': proposed['id'] if op == 'judge' else None}
        result.append(output_row(row, cfg, op, 'source_multiple_choice', prompt, inputs, target, spans,
                                 {'answer_id': correct, 'answer_text': good['text'],
                                  'reason_and_evidence_status': 'not_annotated'}, verifier,
                                 'source_answer_key_with_derived_task', variant, lang, material))
    return result, None


def build_table(row, cfg):
    case = row['input'].get('case')
    if not isinstance(case, dict):
        return None, 'table_case_missing'
    fields, limits, candidates = case['fields'], case['limits'], case['candidates']
    names = [fields['cost'], fields['minimum'], fields['maximum']]
    if len(set(names)) != 3 or len(candidates) < 2:
        return None, 'invalid_table_fields_or_candidates'
    table_value = lambda value: 'null' if value is None else str(value)
    lines = [c['id'] + ': ' + '; '.join(f'{field}={table_value(c[field])}' for field in names) for c in candidates]
    material = '\n'.join(lines)
    known = [(c['id'], field, c[field]) for c in candidates for field in names if type(c[field]) is int]
    all_fields = [(c['id'], field, c[field]) for c in candidates for field in names]
    if not known:
        return None, 'no_known_table_value'
    selector = int(stable(cfg['seed'], 'table', row['sample_id'])[:16], 16)
    cid, field, actual = known[selector % len(known)]
    claims = []
    for i in range(4):
        label_id, label_field, observed = all_fields[(selector + i) % len(all_fields)]
        proposed_value = 1 if observed is None else observed if (selector + i) % 2 == 0 else observed + 1
        conclusion = ('insufficient_information' if observed is None else
                      'supported' if proposed_value == observed else 'contradicted')
        explanation = (f'The table does not report {label_id}.{label_field}.' if observed is None else
                       f'The table reports {label_id}.{label_field}={observed}; the claim states {proposed_value}.')
        claims.append({'id': 's' + str(i + 1), 'candidate': label_id, 'field': label_field,
                       'proposed': proposed_value, 'observed': observed, 'conclusion': conclusion,
                       'reason': explanation})
    def assess(item):
        vals = [item[fields['cost']], item[fields['minimum']], item[fields['maximum']]]
        checks = [None if vals[0] is None else vals[0] <= limits['maximum_cost'],
                  None if vals[1] is None else vals[1] >= limits['minimum_requirement'],
                  None if vals[2] is None else vals[2] <= limits['maximum_requirement']]
        return 'ineligible' if False in checks else 'unknown' if None in checks else 'eligible'
    statuses = [assess(item) for item in candidates]
    eligible = [item for item, status in zip(candidates, statuses) if status == 'eligible']
    if 'unknown' in statuses:
        decision, reason = 'ABSTAIN', 'insufficient_data'
    elif not eligible:
        decision, reason = 'ABSTAIN', 'no_eligible_candidate'
    else:
        decision = min(eligible, key=lambda x: (x[fields['cost']], x['id']))['id']
        reason = 'lowest_cost_eligible_then_id'
    expected = row['reference']
    if (expected['decision'] or 'ABSTAIN') != decision or expected['reason'] != reason:
        raise ValueError('parent table reference mismatch ' + row['sample_id'])
    base = [('material', 'Table:\n' + material + '\n')]
    constraints = (f"{fields['cost']} <= {limits['maximum_cost']}; "
                   f"{fields['minimum']} >= {limits['minimum_requirement']}; "
                   f"{fields['maximum']} <= {limits['maximum_requirement']}")
    draft = f'{cid}.{field} = {actual + 1}'
    corrected = f'{cid}.{field} = {actual}'
    result = []
    for op in OPS:
        pieces = list(base)
        if op == 'produce':
            target, spans = rendered(('answer', material))
            verifier = {'type': 'exact_table_summary', 'expected': material}
        elif op == 'judge':
            claim_text = '\n'.join(f"{x['id']}: {x['candidate']}.{x['field']} = {x['proposed']}" for x in claims)
            pieces += [('candidate_response', 'Claims:\n' + claim_text + '\n')]
            parts = []
            for claim in claims:
                evidence = f"{claim['candidate']}.{claim['field']}={table_value(claim['observed'])}"
                parts.extend([('output_format', claim['id'] + ' | conclusion: '),
                              ('conclusion', claim['conclusion']), ('output_format', ' | evidence: '),
                              ('evidence', evidence), ('output_format', ' | reason: '),
                              ('reason', claim['reason']), ('output_format', '\n')])
            target, spans = rendered(*parts)
            verifier = {'type': 'itemized_table_field_relation', 'claims': claims}
        elif op == 'choose':
            pieces += [('constraints', 'Constraints: ' + constraints + '\n')]
            assessment = '; '.join(c['id'] + '=' + status for c, status in zip(candidates, statuses))
            target, spans = target_json([('decision', decision, 'decision'), ('reason', reason, 'reason'),
                                         ('assessments', assessment, 'evidence')])
            verifier = {'type': 'table_constraint_choice', 'case': case}
        else:
            pieces += [('draft', 'Draft: ' + draft + '\n')]
            target, spans = rendered(('preserved_content', f'{cid}.{field} = '), ('modified_content', str(actual)))
            if target != corrected:
                raise ValueError('table correction mismatch')
            verifier = {'type': 'exact_table_field_edit', 'draft': draft, 'expected': corrected}
        prompt, inputs, variant, lang = make_prompt(cfg, row, 'table', op, pieces)
        result.append(output_row(row, cfg, op, 'synthetic_constraint_table', prompt, inputs, target, spans,
                                 {'decision': decision, 'reason': reason, 'field_value': actual}, verifier,
                                 'programmatic_table', variant, lang, material))
    return result, None


def diff_target(old, new):
    parts = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if j1 != j2:
            parts.append(('preserved_content' if tag == 'equal' else 'modified_content', new[j1:j2]))
    text, spans = rendered(*parts)
    if text != new:
        raise ValueError('diff target reconstruction mismatch')
    return text, spans


def build_code(row, cfg):
    inp, ref = row['input'], row['reference']
    spec, bad, good = inp['specification'], inp['original_code'], ref['corrected_code']
    tests = inp['public_tests'] + ref['hidden_tests']
    if not safe_code.verify(good, tests)['all_passed'] or safe_code.verify(bad, tests)['all_passed']:
        raise ValueError('code parent oracle mismatch ' + row['sample_id'])
    public_tests = json.dumps(inp['public_tests'], ensure_ascii=False, separators=(',', ':'))
    material = spec + '\n' + public_tests
    test_piece = ('verification_cases', 'Public tests: ' + public_tests + '\n')
    base = [('specification', 'Specification: ' + spec + '\n'), test_piece]
    swap = int(stable(cfg['seed'], 'code', row['sample_id'])[:8], 16) % 2
    proposed = good if swap == 0 else bad
    options = [('A', good), ('B', bad)] if swap == 0 else [('A', bad), ('B', good)]
    choice = next(k for k, v in options if v == good)
    result = []
    for op in OPS:
        pieces = list(base)
        if op == 'produce':
            target, spans = rendered(('answer', good))
            verifier = {'type': 'restricted_ast_generated_code_io', 'function_name': 'solve',
                        'public_tests': inp['public_tests'], 'heldout_tests': ref['hidden_tests'],
                        'reference_code_is_one_valid_target': good}
        elif op == 'judge':
            pieces += [('candidate_response', 'Implementation:\n' + proposed + '\n')]
            checked = safe_code.verify(proposed, inp['public_tests'])
            passes = checked['all_passed']
            failed = next((i for i, x in enumerate(checked['results']) if not x['passed']), None)
            if failed is None:
                evidence = f"{checked['passed']}/{checked['total']} supplied cases passed"
            else:
                case = inp['public_tests'][failed]
                actual = checked['results'][failed]['actual']
                evidence = compact({'args': case['args'], 'expected': case['expected'], 'actual': actual})
            target, spans = target_json([('verdict', 'pass' if passes else 'fail', 'conclusion'),
                                         ('evidence', evidence, 'evidence')])
            verifier = {'type': 'restricted_ast_code_judgment', 'proposed_code': proposed,
                        'public_tests': inp['public_tests'], 'expected_verdict': 'pass' if passes else 'fail',
                        'expected_evidence': evidence, 'evidence_semantics': 'first failed case or passed/total'}
        elif op == 'choose':
            if (safe_code.verify(good, inp['public_tests'])['all_passed'] and
                    not safe_code.verify(bad, inp['public_tests'])['all_passed']):
                pieces += [('candidates', ''.join(k + ':\n' + v + '\n' for k, v in options))]
                target, spans = target_json([('choice', choice, 'decision')])
                verifier = {'type': 'restricted_ast_code_choice', 'public_tests': inp['public_tests'],
                            'candidates_by_id': dict(options), 'expected_choice': choice}
            else:
                return None, 'public_tests_do_not_distinguish_code'
        else:
            pieces += [('draft', 'Buggy implementation:\n' + bad + '\n')]
            target, spans = diff_target(bad, good)
            verifier = {'type': 'restricted_ast_generated_code_io', 'function_name': 'solve',
                        'public_tests': inp['public_tests'], 'heldout_tests': ref['hidden_tests'],
                        'original_code': bad, 'reference_code_is_one_valid_target': good}
        prompt, inputs, variant, lang = make_prompt(cfg, row, 'code', op, pieces)
        result.append(output_row(row, cfg, op, 'synthetic_python_repair', prompt, inputs, target, spans,
                                 {'corrected_code': good, 'hidden_tests': ref['hidden_tests']}, verifier,
                                 'restricted_interpreter', variant, lang, material))
    return result, None


def build_edit(row, cfg):
    inp = row['input']
    text, old, new = inp.get('original_text'), inp.get('requested_old'), inp.get('requested_new')
    expected = row['reference'].get('edited_text')
    if not all(isinstance(s, str) and s for s in (text, old, new, expected)) or text.count(old) != 1:
        return None, 'invalid_or_nonunique_edit'
    if expected != text.replace(old, new, 1) or old == new:
        raise ValueError('source exact edit mismatch ' + row['sample_id'])
    wrong = old if old != new else new + '!'
    swap = int(stable(cfg['seed'], 'edit', row['sample_id'])[:8], 16) % 2
    proposed = new if swap == 0 else wrong
    options = [('A', new), ('B', wrong)] if swap == 0 else [('A', wrong), ('B', new)]
    choice = next(k for k,v in options if v == new)
    base = [('material', '原文 / Passage:\n' + text + '\n'),
            ('constraints', f'指定字符串 / Target: {old}\n替换值 / Replacement: {new}\n')]
    before, after = text.split(old)
    result = []
    for op in OPS:
        pieces = list(base)
        if op == 'produce':
            target, spans = rendered(('answer', old))
            verifier = {'type': 'exact_string_extraction', 'expected': old,
                        'counterfactual_edit_not_fact': True}
        elif op == 'judge':
            pieces += [('candidate_response', '建议替换值 / Proposed: ' + proposed + '\n')]
            target, spans = target_json([('verdict', 'match' if proposed == new else 'mismatch', 'conclusion'),
                                         ('reference', new, 'evidence')])
            verifier = {'type': 'exact_replacement_value_judgment', 'proposed': proposed,
                        'replacement': new, 'expected_verdict': 'match' if proposed == new else 'mismatch',
                        'counterfactual_edit_not_fact': True}
        elif op == 'choose':
            pieces += [('candidates', ''.join(k + ': ' + v + '\n' for k, v in options))]
            target, spans = target_json([('choice', choice, 'decision'), ('replacement', new, 'evidence')])
            verifier = {'type': 'exact_replacement_value_choice', 'candidates_by_id': dict(options),
                        'replacement': new, 'expected_choice': choice, 'counterfactual_edit_not_fact': True}
        else:
            target, spans = rendered(('preserved_content', before), ('modified_content', new), ('preserved_content', after))
            if target != expected:
                raise ValueError('edited output mismatch ' + row['sample_id'])
            verifier = {'type': 'exact_replacement', 'original': old, 'replacement': new,
                        'edit_expected_sha256': hashlib.sha256(expected.encode('utf8')).hexdigest(),
                        'counterfactual_edit_not_fact': True}
        prompt, inputs, variant, lang = make_prompt(cfg, row, 'edit', op, pieces, 'zh')
        result.append(output_row(row, cfg, op, 'chinese_counterfactual_edit', prompt, inputs, target, spans,
                                 {'old': old, 'replacement': new}, verifier,
                                 'exact_counterfactual_edit', variant, lang, text))
    return result, None


def classify(row):
    function, source = row.get('function_id'), (row.get('source') or {}).get('dataset_id')
    if function == 'answer_from_given_passage' and source in {'squad', 'tydiqa_primary'}:
        return 'reading_qa_exact_control', build_qa
    if function == 'multiple_choice' and source in {'mmlu_all', 'ai2_arc', 'ceval'}:
        return 'source_multiple_choice', build_mcq
    if function == 'multi_constraint_choice_or_abstain' and source == 'synthetic_constraint_tables_v010':
        return 'synthetic_constraint_table', build_table
    if function == 'executable_python_repair_synthetic' and source == 'synthetic_python_repair_v010':
        return 'synthetic_python_repair', build_code
    if function == 'counterfactual_exact_year_edit' and source == 'wikipedia_zh_20231101':
        return 'chinese_counterfactual_edit', build_edit
    return None, None


def validate_group(rows, parent):
    if len(rows) != 4 or {r['operation'] for r in rows} != set(OPS):
        raise ValueError('missing or repeated operation')
    if len({r['pair_id'] for r in rows}) != 1 or len({r['material_sha256'] for r in rows}) != 1:
        raise ValueError('pair identity mismatch')
    if any(r['group_keys'] != parent['group_keys'] or r['split'] != parent['candidate_split'] for r in rows):
        raise ValueError('source grouping or split mismatch')
    for row in rows:
        for field, key in [('prompt', 'input_spans'), ('target', 'output_spans')]:
            cursor = 0
            for span in row[key]:
                if span['field'] != field or span['start'] != cursor or not span['start'] < span['end'] <= len(row[field]):
                    raise ValueError('nonpartitioning character spans')
                cursor = span['end']
            if cursor != len(row[field]):
                raise ValueError('character span coverage mismatch')


def group_split_audit(cfg, temp_dir):
    import sqlite3
    db = sqlite3.connect(str(temp_dir / 'split_audit.sqlite'))
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('CREATE TABLE groups (g TEXT PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID')
    db.execute('CREATE TABLE source_ids (s TEXT PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID')
    insert = 'INSERT INTO groups VALUES (?, ?) ON CONFLICT(g) DO UPDATE SET mask=mask | excluded.mask'
    insert_id = 'INSERT INTO source_ids VALUES (?, ?) ON CONFLICT(s) DO UPDATE SET mask=mask | excluded.mask'
    source_ids, heldout_ids = [], []
    for config in cfg['inputs']:
        bit = 1 if config['split'] == 'candidate_train' else 2
        with (ROOT / config['path']).open(encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                db.executemany(insert, ((str(g), bit) for g in row['group_keys']))
                source_ids.append((row['sample_id'], bit))
                if len(source_ids) == 10000:
                    db.executemany(insert_id, source_ids)
                    source_ids.clear()
        print('SPLIT_AUDIT_SOURCE', config['path'], flush=True)
    if source_ids:
        db.executemany(insert_id, source_ids)
    train_validation_overlap = db.execute('SELECT COUNT(*) FROM groups WHERE mask=3').fetchone()[0]
    train_validation_id_overlap = db.execute('SELECT COUNT(*) FROM source_ids WHERE mask=3').fetchone()[0]
    # Some request schemas omit grouping identifiers; never treat that as a zero-overlap check.
    request_count = 0
    requests_with_groups = 0
    with (ROOT / cfg['parent_final_test_requests']).open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            request_count += 1
            groups = row.get('group_keys') or []
            requests_with_groups += bool(groups)
            db.executemany(insert, ((str(g), 4) for g in groups))
            heldout_ids.append((row['sample_id'],))
    final_train_ids_overlap = 0
    final_validation_ids_overlap = 0
    for entry in heldout_ids:
        item = db.execute('SELECT mask FROM source_ids WHERE s=?', entry).fetchone()
        if item:
            final_train_ids_overlap += bool(item[0] & 1)
            final_validation_ids_overlap += bool(item[0] & 2)
    counts = dict(db.execute('SELECT mask,COUNT(*) FROM groups GROUP BY mask').fetchall())
    db.commit()
    db.close()
    observed_final_group_overlap = counts.get(5, 0) + counts.get(6, 0) + counts.get(7, 0)
    if (train_validation_overlap or train_validation_id_overlap or observed_final_group_overlap or
            final_train_ids_overlap or final_validation_ids_overlap):
        raise ValueError('known group or sample ID leakage ' + repr(counts))
    complete_groups = request_count > 0 and requests_with_groups == request_count
    return {'known_group_masks': counts, 'train_validation_group_overlap': train_validation_overlap,
            'train_validation_sample_id_overlap': train_validation_id_overlap,
            'parent_final_requests': request_count, 'parent_final_requests_with_group_keys': requests_with_groups,
            'parent_final_group_overlap': observed_final_group_overlap if complete_groups else None,
            'parent_final_group_check': 'complete' if complete_groups else 'unavailable_missing_group_keys',
            'parent_final_train_sample_id_overlap': final_train_ids_overlap,
            'parent_final_validation_sample_id_overlap': final_validation_ids_overlap,
            'scope': 'inherited exact group keys and sample IDs only; final requests scanned, references not read'}


class ParquetSink:
    def __init__(self, root, batch_size):
        self.root, self.batch_size = root, batch_size
        self.buffers, self.writers = {}, {}

    def add(self, row):
        key = (row['split'], row['operation'])
        buf = self.buffers.setdefault(key, [])
        buf.append(row)
        if len(buf) >= self.batch_size:
            self.flush(key)

    def flush(self, key):
        buf = self.buffers.get(key, [])
        if not buf:
            return
        if key not in self.writers:
            destination = self.root / key[0] / (key[1] + '.parquet')
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.writers[key] = pq.ParquetWriter(destination, SCHEMA, compression='zstd')
        self.writers[key].write_table(pa.Table.from_pylist(buf, schema=SCHEMA))
        buf.clear()

    def close(self):
        for key in list(self.buffers):
            self.flush(key)
        for writer in self.writers.values():
            writer.close()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    dest = ROOT / cfg['output_directory']
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if shutil.disk_usage(ROOT).free < cfg['minimum_free_bytes']:
        raise OSError('insufficient free disk for build')
    for item in cfg['inputs']:
        path = ROOT / item['path']
        if digest(path) != item['sha256']:
            raise ValueError('source digest mismatch ' + item['path'])
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()
    print('SPLIT_AUDIT_BEGIN', flush=True)
    split_audit = group_split_audit(cfg, partial)
    sink = ParquetSink(partial, cfg['batch_rows'])
    counts = collections.Counter()
    rejects = collections.Counter()
    parent_counts = collections.Counter()
    examples = {}
    seen_pair_ids = set()
    for item in cfg['inputs']:
        n = 0
        with (ROOT / item['path']).open(encoding='utf8') as handle:
            for line in handle:
                row = json.loads(line); n += 1
                if row['candidate_split'] != item['split']:
                    raise ValueError('source split mismatch ' + row['sample_id'])
                family, builder = classify(row)
                if not builder:
                    continue
                parent_counts[(item['split'], family)] += 1
                row['_version'] = item['version']
                generated, reason = builder(row, cfg)
                if reason:
                    rejects[(item['split'], family, reason)] += 1
                    continue
                validate_group(generated, row)
                pair_id = generated[0]['pair_id']
                if pair_id in seen_pair_ids:
                    raise ValueError('duplicate pair id ' + pair_id)
                seen_pair_ids.add(pair_id)
                for record in generated:
                    sink.add(record)
                    counts[(record['split'], record['operation'], record['task_family'], record['language'])] += 1
                ex_key = (item['split'], family, row.get('language', 'und'))
                if ex_key not in examples:
                    examples[ex_key] = generated
                if len(seen_pair_ids) % 20000 == 0:
                    print('BUILD_PROGRESS', len(seen_pair_ids), 'groups', item['path'], flush=True)
        if n != item['expected_rows']:
            raise ValueError('source row count mismatch ' + item['path'])
        print('SOURCE_DONE', item['path'], n, 'groups', len(seen_pair_ids), flush=True)
    sink.close()
    for split in ('candidate_train', 'candidate_validation'):
        op_counts = [sum(v for (s, o, _, _), v in counts.items() if s == split and o == op) for op in OPS]
        if not op_counts[0] or len(set(op_counts)) != 1:
            raise ValueError('unbalanced group operations ' + repr(op_counts))
    examples_path = partial / 'review_examples.jsonl'
    with examples_path.open('x', encoding='utf8', newline='\n') as f:
        for key in sorted(examples):
            for record in examples[key]:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
    files = {}
    for path in sorted(partial.glob('*/*.parquet')):
        metadata = pq.ParquetFile(path).metadata
        files[str(path.relative_to(partial)).replace('\\', '/')] = {
            'rows': metadata.num_rows, 'bytes': path.stat().st_size, 'sha256': digest(path)}
    total = sum(v['rows'] for v in files.values())
    if total != 4 * len(seen_pair_ids):
        raise ValueError('parquet total mismatch')
    flat = lambda c: [{'keys': list(k), 'count': v} for k, v in sorted(c.items())]
    manifest = {
        'dataset_id': cfg['dataset_id'], 'version': cfg['version'],
        'status': 'built_rule_checked_candidate_not_human_reviewed',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'config_sha256': digest(CONFIG), 'builder_sha256': digest(Path(__file__)),
        'verifier_sha256': digest(ROOT / 'scripts/safe_code_verifier_v0_10.py'),
        'sources': cfg['inputs'], 'parent_final_requests_sha256': digest(ROOT / cfg['parent_final_test_requests']),
        'parent_final_references_not_opened': True,
        'candidate_parent_counts': flat(parent_counts), 'rejected_parent_counts': flat(rejects),
        'rows_by_split_operation_family_language': flat(counts),
        'matched_groups': len(seen_pair_ids), 'rows': total, 'files': files,
        'review_examples_sha256': digest(examples_path), 'split_audit': split_audit,
        'span_convention': 'Unicode codepoint character offsets [start,end) into prompt or target; role annotations are program-derived and unreviewed',
        'limitations': [
            'Each group yields four related records; rows are not independent materials.',
            'Reading Judge/Choose use literal substring presence; reading Change uses source answer spans. They do not by themselves measure semantic reasoning or independent answer verification.',
            'Reading negative strings are artificial, often easy, and do not imply a real answer is semantically false.',
            'Table and Python data are synthetic, use limited templates, and Python verifier supports only an expression subset.',
            'Chinese editing is counterfactual exact replacement, not a claim about facts.',
            'Sources include noncommercial/share-alike/unknown conditions; source rights and semantic labels are unreviewed.',
            'Known group IDs cannot detect all paraphrases, cross-source translations or pretraining exposure.',
            'Candidate validation is not a newly human-validated final test. The prior final test remains a separate held-out component.',
            'No DPO pair, RL reward or NLFT feedback is fabricated; only explicitly available exact rules or source preference can be used after review.',
        ],
    }
    (partial / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('BUILD_COMPLETE', 'groups', len(seen_pair_ids), 'rows', total, 'destination', dest, flush=True)
    print('FILES', json.dumps(files, ensure_ascii=False), flush=True)
    print('REJECTS', json.dumps(flat(rejects), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
