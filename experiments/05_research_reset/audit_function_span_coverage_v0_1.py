#!/usr/bin/env python3
"""Audit candidate span-token coverage in the v0.2 frozen training view."""
from __future__ import annotations

import collections
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
VIEW = BASE / 'function_gradient_weighting_v0_2/data'
ANNOTATION = BASE / 'function_spans_candidate_v0_1/annotations.jsonl'
DEST = BASE / 'function_gradient_weighting_v0_2/audits/span_coverage_v0_1.json'
FOCUS = {'produce': {'answer_candidate'}, 'judge': {'conclusion_label', 'evidence_locator', 'evidence_value'},
         'choose': {'selection_candidate', 'abstention_candidate'}, 'change': {'modified_candidate'}}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads((VIEW / 'manifest.json').read_text(encoding='utf8'))
    if manifest['train_sha256'] != sha(VIEW / 'train.jsonl') or manifest['annotation_sha256'] != sha(ANNOTATION):
        raise ValueError('frozen source checksum mismatch')
    rows, annotations = read(VIEW / 'train.jsonl'), read(ANNOTATION)
    ann = {row['sample_id']: row for row in annotations}
    if len(ann) != len(annotations) or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('duplicate ID')
    groups = collections.defaultdict(lambda: {'samples': 0, 'without_focus_tokens': 0, 'target_tokens': 0,
        'focus_tokens': 0, 'ambiguous_tokens': 0, 'missing_focus_but_character_span': 0, 'fractions': []})
    for row in rows:
        item = ann[row['sample_id']]
        if (item['operation'], item['task_kind']) != (row['operation'], row['task_kind']):
            raise ValueError('row/annotation contract mismatch')
        tokens = item['token_roles']
        selected = sum(role in FOCUS[row['operation']] for role in tokens)
        has_chars = any(span['role'] in FOCUS[row['operation']] for span in item['spans'])
        for key in (row['operation'], row['operation'] + '/' + row['task_kind']):
            group = groups[key]
            group['samples'] += 1
            group['without_focus_tokens'] += int(selected == 0)
            group['target_tokens'] += len(tokens)
            group['focus_tokens'] += selected
            group['ambiguous_tokens'] += sum(role == 'ambiguous' for role in tokens)
            group['missing_focus_but_character_span'] += int(selected == 0 and has_chars)
            if tokens:
                group['fractions'].append(selected / len(tokens))
    result = {}
    for key, group in sorted(groups.items()):
        fractions = group.pop('fractions')
        result[key] = {**group, 'median_focus_fraction': statistics.median(fractions) if fractions else None}
    result = {'status': 'complete', 'train_sha256': sha(VIEW / 'train.jsonl'),
        'annotation_sha256': sha(ANNOTATION), 'manifest_sha256': sha(VIEW / 'manifest.json'),
        'audit_script_sha256': sha(Path(__file__)), 'groups': result,
        'limitations': ['Coverage measures rule-derived candidates, not semantic quality.',
            'A zero-focus answer still participates fully in ordinary SFT; v0.2 assigns it neutral direction weight.',
            'Cross-role token boundaries are excluded from focus, even when some characters are marked modified.',
            'Output-only token labels cannot express deleted input characters by themselves.']}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('x', encoding='utf8', newline='\n') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write('\n')
    print('FUNCTION_SPAN_COVERAGE_AUDIT_COMPLETE', str(DEST), sha(DEST), flush=True)
    print(json.dumps(result['groups'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
