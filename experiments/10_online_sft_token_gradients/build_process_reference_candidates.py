#!/usr/bin/env python3
"""Build an auditable, source-grouped process-data candidate, not a gold set.

Reads only the existing project candidate_train partition.  GSM8K source
solutions are preserved; three task views use deterministic program-generated
contracts.  ANLI explanations stay quarantined rather than being paired with
labels as training targets.  No model generates training answers.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import time


ROOT = Path.cwd()
SOURCE = ROOT / 'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl'
SOURCE_SHA = 'f87e66af73f480ca57a3245aa0fe37a9a2c867aaa51026a24dcd523abc1e147e'
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.1'
PARTIAL = DEST.with_name(DEST.name + '.partial')
SEED = 'gradient-process-candidates-v0.1-20261119'
OPS = ('produce', 'judge', 'choose', 'change')
MARKER = re.compile(r'<<([^<>\n]+?)=([^<>\n]+?)>>')
VISIBLE = re.compile(r'^[ \t]*\$?[ \t]*(-?(?:\d[\d,]*)(?:\.\d+)?)')


def digest(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def file_sha(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def number(value):
    return Fraction(value.strip().replace(',', ''))


def calculate(expression):
    if len(expression) > 100:
        raise ValueError('long_expression')
    tree = ast.parse(expression.replace(',', ''), mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 40:
        raise ValueError('complex_expression')

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        raise ValueError('unsupported_expression')

    result = visit(tree)
    if abs(result.numerator) > 10**15 or result.denominator > 10**12:
        raise ValueError('expression_result_too_large')
    return result


def compact(value):
    return re.sub(r'[\s,$]', '', value)


def natural_text(value):
    return MARKER.sub('', value).replace('#### ', 'Final answer: ')


def make_math_views(row):
    question = row['input']['question']
    original = row['reference']['output_text']
    matches = list(MARKER.finditer(original))
    if len(matches) < 2:
        raise ValueError('fewer_than_two_annotated_calculations')
    try:
        values = [number(m.group(2)) for m in matches]
        if any(calculate(m.group(1)) != v for m, v in zip(matches, values)):
            raise ValueError('annotation_does_not_match_calculation')
        if number(row['reference']['final_number']) != values[-1]:
            raise ValueError('final_differs_from_last_annotation')
    except (ArithmeticError, SyntaxError, TypeError, KeyError, ValueError) as exc:
        raise ValueError('unverified_annotations_or_final') from exc

    clean_original = natural_text(original)
    eligible = []
    for match, value in zip(matches, values):
        rhs = match.group(2).strip()
        if not re.fullmatch(r'-?\d[\d,]*', rhs):
            continue
        visible = VISIBLE.match(original[match.end():])
        prefix = compact(MARKER.sub('', original[max(0, match.start() - 300):match.start()]))
        expression = match.group(1).strip()
        needle = compact(expression) + '='
        if not visible or number(visible.group(1)) != value or not prefix.endswith(needle):
            continue
        # The requested correction must identify exactly one displayed formula.
        if compact(clean_original).count(needle) != 1:
            continue
        eligible.append((match, visible, expression, rhs, value))
    if not eligible:
        raise ValueError('no_unique_reconstructable_displayed_calculation')
    selector = int(digest(SEED + '|' + row['sample_id'])[:16], 16)
    match, visible, expression, rhs, value = eligible[selector % len(eligible)]
    correct = int(value)
    delta = -1 if selector % 2 and correct != 0 else 1
    wrong = correct + delta
    original_visible = visible.group(1)
    wrong_visible = format(wrong, ',') if ',' in original_visible else str(wrong)
    first = match.end() + visible.start(1)
    last = match.end() + visible.end(1)
    if original[first:last] != original_visible:
        raise ValueError('visible_number_offset_mismatch')
    corrupted = natural_text(original[:first] + wrong_visible + original[last:])
    if corrupted == clean_original or number(wrong_visible) == calculate(expression):
        raise ValueError('non_effective_numeric_perturbation')
    rendered_correct = original_visible
    is_true = bool((selector >> 4) & 1)
    proposed = rendered_correct if is_true else wrong_visible
    verdict = 'correct' if is_true else 'incorrect'
    explanation = (f'The proposed result is {verdict}. '
                   f'{expression} = {rendered_correct}; the proposed value is {proposed}.')
    correct_first = bool((selector >> 5) & 1)
    a, b = (rendered_correct, wrong_visible) if correct_first else (wrong_visible, rendered_correct)
    chosen = 'A' if correct_first else 'B'
    views = {
        'produce': {
            'prompt': f'Solve the following problem and show the calculations.\n\n{question}',
            'target': clean_original,
            'reference_origin': 'upstream_gsm8k_solution_format_normalized',
        },
        'judge': {
            'prompt': f'Consider this problem:\n{question}\n\nA calculation states {expression} = {proposed}. '
                      'Is this specific calculation numerically correct? Explain using the correct value.',
            'target': explanation,
            'reference_origin': 'program_generated_numeric_check_and_explanation',
        },
        'choose': {
            'prompt': f'Consider this problem:\n{question}\n\nWhich calculation gives the correct value? '
                      f'Explain your choice.\nA: {expression} = {a}\nB: {expression} = {b}',
            'target': f'{chosen} is correct: {expression} = {rendered_correct}. '
                      f'The other option gives {wrong_visible}.',
            'reference_origin': 'program_generated_numeric_choice_and_explanation',
        },
        'change': {
            'prompt': f'Problem:\n{question}\n\nWorking with one altered calculation:\n{corrupted}\n\n'
                      f'Correct the displayed result of {expression}. Keep every other character unchanged, '
                      'including the final answer. Return the entire corrected working.',
            'target': clean_original,
            'reference_origin': 'upstream_gsm8k_solution_format_normalized',
        },
    }
    if any(not view['prompt'] or not view['target'] for view in views.values()):
        raise ValueError('empty_prompt_or_target')
    meta = {'expression': expression, 'correct_displayed_value': rendered_correct,
            'altered_displayed_value': wrong_visible, 'judge_proposed_correct': is_true,
            'correct_choice': chosen, 'annotated_calculations_checked': len(matches),
            'only_one_visible_number_changed_before_annotation_removal': True}
    return views, meta


def json_writer(stack, path):
    raw = stack.enter_context(path.open('xb'))
    compressed = stack.enter_context(gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0))
    return stack.enter_context(io.TextIOWrapper(compressed, encoding='utf8', newline='\n'))


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def main():
    if DEST.exists() or PARTIAL.exists():
        raise FileExistsError('Refusing to overwrite destination or incomplete build')
    PARTIAL.mkdir(parents=True)
    counts = Counter()
    lengths = {op: [] for op in OPS}
    samples = []
    seen_gsm_groups = set()
    source_hasher = hashlib.sha256()
    start = time.monotonic()
    with ExitStack() as stack:
        writers = {(split, op): json_writer(stack, PARTIAL / f'{split}_{op}.jsonl.gz')
                   for split in ('trajectory_train', 'unseen_holdout') for op in OPS}
        anli_out = json_writer(stack, PARTIAL / 'quarantine_anli_source_reasons.jsonl.gz')
        with SOURCE.open('rb') as stream:
            for line in stream:
                source_hasher.update(line)
                if b'"gsm8k"' not in line and b'"anli"' not in line:
                    continue
                row = json.loads(line)
                source = row.get('source', {}).get('dataset_id')
                if source == 'anli':
                    counts['anli_source_rows'] += 1
                    reason = row.get('reference', {}).get('annotator_reason')
                    if isinstance(reason, str) and len(reason.strip()) >= 10:
                        # Preserve verbatim for later independent review; do not assemble SFT targets.
                        write_row(anli_out, {'sample_id': row['sample_id'], 'group_keys': row['group_keys'],
                            'input': row['input'], 'source': row['source'], 'reference': row['reference'],
                            'status': 'quarantined_label_reason_alignment_unreviewed'})
                        counts['anli_quarantined_with_source_reason'] += 1
                    continue
                if source != 'gsm8k':
                    continue
                counts['gsm8k_source_rows'] += 1
                group_keys = row.get('group_keys') or []
                if len(group_keys) != 1 or not group_keys[0].startswith('gsm8k_question:'):
                    counts['gsm8k_rejected_invalid_group'] += 1
                    continue
                group = group_keys[0]
                if group in seen_gsm_groups:
                    counts['gsm8k_rejected_duplicate_group'] += 1
                    continue
                seen_gsm_groups.add(group)
                try:
                    views, check = make_math_views(row)
                except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
                    counts['gsm8k_rejected_' + str(exc)] += 1
                    continue
                split = ('unseen_holdout' if int(digest(SEED + '|split|' + group)[:12], 16) % 5 == 0
                         else 'trajectory_train')
                pair_id = 'process-gsm8k-v0.1:' + digest(group)[:24]
                common = {'schema_version': 'gradient_process_candidates_v0.1', 'pair_id': pair_id,
                    'parent_sample_id': row['sample_id'], 'split': split,
                    'task_family': 'gsm8k_arithmetic_reasoning', 'language': 'en',
                    'source_dataset': 'gsm8k', 'source': row['source'], 'group_keys': group_keys,
                    'material_sha256': digest(row['input']['question']), 'checks': check,
                    'quality_status': 'program_checks_only_source_semantics_unreviewed'}
                for operation, view in views.items():
                    entry = {**common, 'sample_id': pair_id + ':' + operation, 'operation': operation, **view}
                    write_row(writers[(split, operation)], entry)
                    lengths[operation].append(len(view['target']))
                    counts[f'{split}_{operation}_rows'] += 1
                counts[f'{split}_groups'] += 1
                counts['judge_true' if check['judge_proposed_correct'] else 'judge_false'] += 1
                counts['choose_correct_' + check['correct_choice']] += 1
                # Never put held-out references into the development review sample.
                if split == 'trajectory_train':
                    rank = digest(SEED + '|review|' + pair_id)
                    samples.append((rank, {'pair_id': pair_id, 'split': split, 'source_question': row['input']['question'],
                                           'source_answer': row['reference']['output_text'], 'checks': check, 'views': views}))
    actual_source_sha = source_hasher.hexdigest()
    if actual_source_sha != SOURCE_SHA:
        raise ValueError('Source hash mismatch; incomplete output left in ' + str(PARTIAL))
    if not counts['trajectory_train_groups'] or not counts['unseen_holdout_groups']:
        raise ValueError('Missing either material split')
    for split in ('trajectory_train', 'unseen_holdout'):
        if any(counts[f'{split}_{op}_rows'] != counts[f'{split}_groups'] for op in OPS):
            raise ValueError('Unbalanced operation views')
    review = [item for _, item in sorted(samples, key=lambda x: x[0])[:20]]
    with (PARTIAL / 'review_samples.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in review:
            write_row(out, row)
    file_hashes = {path.name: {'sha256': file_sha(path), 'bytes': path.stat().st_size}
                   for path in sorted(PARTIAL.iterdir()) if path.is_file()}
    manifest = {
        'dataset_id': 'gradient_process_candidates', 'version': 'v0.1',
        'status': 'candidate_program_checks_only_not_independently_reviewed',
        'source_file': str(SOURCE.relative_to(ROOT)), 'source_sha256': actual_source_sha,
        'source_partition': 'existing project candidate_train only; official test not read',
        'source_rights': {'gsm8k': 'MIT per source card', 'anli': 'CC BY-NC 4.0 per source card'},
        'split': 'stable hash by existing GSM8K question group; 20% unseen_holdout, 80% trajectory_train',
        'counts': dict(sorted(counts.items())),
        'target_length_characters': {op: {'median': statistics.median(values), 'min': min(values), 'max': max(values)}
                                     for op, values in lengths.items()},
        'files': file_hashes,
        'limitations': [
            'English school-math arithmetic only; not representative of all four functions, domains, or languages.',
            'Checks cover annotated arithmetic and final number, not semantic validity of the word problem or all unannotated reasoning.',
            'Judge and Choose prompts, labels and explanations are program generated and formulaic.',
            'Change largely copies the input working; this is a deliberate restriction, not general editing.',
            'Natural source solutions and labels have not had independent human review.',
            'Exact source-group separation does not rule out paraphrase or base-model pretraining contamination.',
            'ANLI reasons are quarantined because label and explanation can conflict; no ANLI SFT targets are made.',
        ],
        'elapsed_seconds': round(time.monotonic() - start, 2),
    }
    (PARTIAL / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    PARTIAL.rename(DEST)
    print('PROCESS_CANDIDATES_COMPLETE', json.dumps({'counts': manifest['counts'],
          'lengths': manifest['target_length_characters'], 'elapsed_seconds': manifest['elapsed_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    raise SystemExit('Quarantined: arithmetic-only construction does not match the functional-process research objective.')
