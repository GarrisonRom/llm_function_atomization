#!/usr/bin/env python3
"""Create candidate output-role spans without changing the frozen training view.

The labels are syntax- or task-contract-derived candidates. They are not semantic
truth and are deliberately kept separate from the training JSONL. Ambiguous
outputs and tokenizer boundaries are recorded as unknown instead of guessed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from difflib import SequenceMatcher
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'configs/training/scm_method_factorial_v0_1.json'
ROLE_VERSION = 'candidate_output_roles_v0_1'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def add_span(spans, text, start, end, role, basis, confidence='candidate'):
    if not (0 <= start <= end <= len(text)) or start == end:
        return
    spans.append({'start': start, 'end': end, 'text': text[start:end], 'role': role,
                  'basis': basis, 'confidence': confidence})


def add_line_fields(target, start, fields, roles, spans, basis):
    if len(fields) != len(roles) or any(not field for field in fields):
        return False
    cursor = start
    for i, (field, role) in enumerate(zip(fields, roles)):
        # The contract is delimiter based; use the known field length at the current position.
        if target[cursor:cursor + len(field)] != field:
            return False
        add_span(spans, target, cursor, cursor + len(field), role, basis)
        cursor += len(field)
        if i + 1 < len(fields):
            if target[cursor:cursor + 1] != '|':
                return False
            add_span(spans, target, cursor, cursor + 1, 'output_format', basis)
            cursor += 1
    return True


def annotate_target(row):
    target = row['target']
    spans = []
    issues = []
    operation, task = row['operation'], row['task_kind']
    context = row.get('context') or {}
    basis = f'{operation}/{task}/contract'

    if operation == 'produce' and task in ('number', 'span'):
        if target:
            add_span(spans, target, 0, len(target), 'answer_candidate', basis)
        else:
            issues.append('empty_target')
    elif operation == 'choose' and task == 'mcq':
        allowed = set(context.get('ids') or [])
        if target in allowed:
            add_span(spans, target, 0, len(target), 'selection_candidate', basis)
        else:
            issues.append('selection_not_in_context_ids')
    elif operation == 'choose' and task == 'table_choice':
        if target == 'ABSTAIN':
            add_span(spans, target, 0, len(target), 'abstention_candidate', basis)
        else:
            fields = target.split('|')
            if len(fields) == 2 and fields[0] == context.get('decision') and fields[1] == context.get('reason'):
                if not add_line_fields(target, 0, fields, ('selection_candidate', 'decision_reason_candidate'), spans, basis):
                    issues.append('table_choice_offset_failure')
            else:
                issues.append('table_choice_contract_mismatch')
    elif operation == 'judge' and task in ('table_judge', 'scifact_judge', 'anli_label_only'):
        expected = {'table_judge': 5, 'scifact_judge': 3, 'anli_label_only': 2}[task]
        role_order = {
            'table_judge': ('item_id', 'conclusion_label', 'evidence_locator', 'evidence_value', 'reason_text_candidate'),
            'scifact_judge': ('item_id', 'conclusion_label', 'evidence_locator'),
            'anli_label_only': ('item_id', 'conclusion_label'),
        }[task]
        offset = 0
        for line in target.splitlines(keepends=True):
            body = line.rstrip('\r\n')
            fields = body.split('|')
            line_spans = []
            if len(fields) != expected or not add_line_fields(body, 0, fields, role_order, line_spans, basis):
                issues.append('malformed_structured_line')
                add_span(spans, target, offset, offset + len(body), 'unknown', basis, 'unknown')
            else:
                # Move the offsets created against the line into the target string.
                for item in line_spans:
                    item['start'] += offset
                    item['end'] += offset
                spans.extend(line_spans)
                if line.endswith(('\n', '\r')):
                    add_span(spans, target, offset + len(body), offset + len(line), 'output_format', basis)
            offset += len(line)
        if not target:
            issues.append('empty_target')
    elif operation == 'change' and task == 'redact':
        original, old, replacement = context.get('original'), context.get('old'), context.get('replacement')
        expected = original.replace(old, replacement, 1) if all(isinstance(x, str) and x for x in (original, old, replacement)) and original.count(old) == 1 else None
        if expected is None or target != expected:
            issues.append('redact_contract_mismatch')
            add_span(spans, target, 0, len(target), 'unknown', basis, 'unknown')
        else:
            start = original.index(old)
            end = start + len(replacement)
            add_span(spans, target, 0, start, 'preserved_candidate', basis)
            add_span(spans, target, start, end, 'modified_candidate', basis)
            add_span(spans, target, end, len(target), 'preserved_candidate', basis)
    elif operation == 'change' and task == 'python':
        original = (context.get('original_code') or '')
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, original, target, autojunk=False).get_opcodes():
            if tag == 'equal':
                add_span(spans, target, j1, j2, 'preserved_candidate', basis)
            elif tag in ('replace', 'insert'):
                add_span(spans, target, j1, j2, 'modified_candidate', basis)
            elif tag == 'delete':
                issues.append('deleted_input_region')
        if not target:
            issues.append('empty_target')
    else:
        issues.append('unsupported_contract')
        add_span(spans, target, 0, len(target), 'unknown', basis, 'unknown')

    spans.sort(key=lambda x: (x['start'], x['end'], x['role']))
    return spans, issues


def token_roles(tokenizer, target, spans):
    encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    roles, issues = [], []
    for token_id, (start, end) in zip(ids, offsets):
        candidates = {x['role'] for x in spans if start < end and x['start'] < end and x['end'] > start}
        covered = all(any(x['start'] <= point < x['end'] for x in spans) for point in range(start, end))
        if start == end or end > len(target):
            role = 'unknown'
            issues.append('zero_or_invalid_token_offset')
        elif not covered:
            role = 'unknown'
            issues.append('uncovered_token_offset')
        elif len(candidates) == 1:
            role = next(iter(candidates))
        else:
            role = 'ambiguous'
            issues.append('token_crosses_candidate_roles')
        roles.append(role)
    return ids, roles, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    config = Path(args.config)
    cfg = json.loads(config.read_text(encoding='utf8'))
    data_dir = ROOT / cfg['data_directory']
    source = data_dir / 'mixed_candidate_train.jsonl'
    manifest_path = data_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['sample_sha256'] != sha(source) or manifest['config_sha256'] != sha(ROOT / cfg['location_config']):
        raise ValueError('frozen data/config provenance mismatch')
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT / destination
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_name(destination.name + '.partial')
    if partial.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError('fast tokenizer is required for offset alignment')
    counts = collections.Counter()
    issue_counts = collections.Counter()
    role_counts = collections.Counter()
    annotations = partial / 'annotations.jsonl'
    rows = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines() if line.strip()]
    ids_seen = set()
    tokenizer_files = {name: sha(ROOT / cfg['model'] / name) for name in
                       ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
                       if (ROOT / cfg['model'] / name).is_file()}
    with annotations.open('x', encoding='utf8', newline='\n') as out:
        for row in rows:
            if row['sample_id'] in ids_seen:
                raise ValueError('duplicate sample id')
            ids_seen.add(row['sample_id'])
            spans, issues = annotate_target(row)
            ids, roles, token_issues = token_roles(tokenizer, row['target'], spans)
            issues = sorted(set(issues + token_issues))
            counts[(row['operation'], row['task_kind'])] += 1
            issue_counts.update(f'{row["operation"]}/{row["task_kind"]}:{x}' for x in issues)
            role_counts.update(f'{row["operation"]}/{row["task_kind"]}:{x}' for x in roles)
            out.write(json.dumps({'sample_id': row['sample_id'], 'operation': row['operation'],
                'task_kind': row['task_kind'], 'language': row['language'], 'source': row['source'],
                'group_keys': row.get('group_keys', []), 'target_chars': len(row['target']),
                'target_tokens': len(ids), 'spans': spans, 'token_roles': roles,
                'issues': issues, 'role_schema': ROLE_VERSION, 'review_status': 'unreviewed_candidate'}, ensure_ascii=False) + '\n')
    summary = {'status': 'complete', 'role_schema': ROLE_VERSION, 'rows': len(rows),
               'source_sha256': sha(source), 'source_manifest_sha256': sha(manifest_path),
               'config_sha256': sha(config), 'tokenizer': str(ROOT / cfg['model']),
               'tokenizer_file_sha256': tokenizer_files, 'script_sha256': sha(Path(__file__)),
               'annotation_sha256': sha(annotations), 'counts_by_task': {'/'.join(k): v for k, v in sorted(counts.items())},
               'role_token_counts': dict(sorted(role_counts.items())),
               'issue_counts': dict(sorted(issue_counts.items())),
               'limitations': ['Roles are contract-derived candidates, not semantic truth.',
                               'Unknown and ambiguous token boundaries are retained.',
                               'A role label does not prove a causal function-specific parameter direction.',
                               'The view is for diagnosis; it is not automatically a training dataset.']}
    (partial / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, destination)
    print('FUNCTION_SPAN_ANNOTATION_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
