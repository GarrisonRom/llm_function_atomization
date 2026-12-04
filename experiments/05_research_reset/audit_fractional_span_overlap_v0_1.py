#!/usr/bin/env python3
"""Read-only coverage audit for char-overlap candidate token weights.

Reports what a hypothetical overlap-aware token mask would include. This does
not change any training annotations, model, optimizer, or running experiment.
Character fractions are heuristics, not causal fractions of a token's effect.
"""
from __future__ import annotations

import collections
import hashlib
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
VIEW = BASE / 'function_gradient_weighting_v0_2/data'
ANN = BASE / 'function_spans_candidate_v0_1/annotations.jsonl'
DEST = BASE / 'function_gradient_weighting_v0_2/audits/fractional_span_overlap_v0_1.json'
FOCUS = {'produce': {'answer_candidate'}, 'judge': {'conclusion_label', 'evidence_locator', 'evidence_value'},
         'choose': {'selection_candidate', 'abstention_candidate'}, 'change': {'modified_candidate'}}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf8') as h:
        return [json.loads(line) for line in h if line.strip()]


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads((VIEW / 'manifest.json').read_text(encoding='utf8'))
    if manifest['train_sha256'] != sha(VIEW / 'train.jsonl') or manifest['annotation_sha256'] != sha(ANN):
        raise ValueError('source checksum mismatch')
    model = ROOT / 'models/base/qwen3_1_7b'
    for name, expected in manifest['tokenizer_file_sha256'].items():
        if sha(model / name) != expected:
            raise ValueError('tokenizer checksum mismatch')
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise ValueError('fast tokenizer required')
    annotations = read(ANN)
    ann = {r['sample_id']: r for r in annotations}
    rows = read(VIEW / 'train.jsonl')
    if len(ann) != len(annotations) or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate ID')
    def group():
        return {'samples': 0, 'previous_zero_focus': 0, 'recovered_zero_focus': 0,
                'still_zero_focus': 0, 'previous_focus_tokens': 0, 'new_overlap_tokens': 0,
                'new_overlap_fraction_sum': 0.0, 'invalid_offsets': 0, 'fraction_values': []}
    groups = collections.defaultdict(group)
    examples = []
    for row in rows:
        item = ann[row['sample_id']]
        target = row['target']
        encoded = tok(target, add_special_tokens=False, return_offsets_mapping=True)
        if len(encoded['input_ids']) != len(item['token_roles']):
            raise ValueError('token count mismatch')
        previously = sum(role in FOCUS[row['operation']] for role in item['token_roles'])
        focus_chars = set()
        for span in item['spans']:
            if span['role'] in FOCUS[row['operation']]:
                focus_chars.update(range(span['start'], span['end']))
        newly, invalid = [], 0
        for (start, end), role in zip(encoded['offset_mapping'], item['token_roles'], strict=True):
            if not (0 <= start < end <= len(target)):
                invalid += 1
                continue
            overlap = sum(pos in focus_chars for pos in range(start, end))
            fraction = overlap / (end - start)
            if role in FOCUS[row['operation']] and fraction != 1.0:
                raise ValueError('existing focus token is not fully covered')
            if fraction > 0 and role not in FOCUS[row['operation']]:
                newly.append(fraction)
                if len(examples) < 6 and row['task_kind'] == 'python':
                    examples.append({'sample_id': row['sample_id'], 'original_role': role,
                        'token_text': target[start:end], 'overlap_characters': overlap,
                        'token_characters': end - start, 'heuristic_fraction': fraction})
        for key in (row['operation'], row['operation'] + '/' + row['task_kind']):
            g = groups[key]
            g['samples'] += 1
            g['previous_zero_focus'] += int(previously == 0)
            g['recovered_zero_focus'] += int(previously == 0 and bool(newly))
            g['still_zero_focus'] += int(previously == 0 and not newly)
            g['previous_focus_tokens'] += previously
            g['new_overlap_tokens'] += len(newly)
            g['new_overlap_fraction_sum'] += sum(newly)
            g['invalid_offsets'] += invalid
            g['fraction_values'].extend(newly)
    result = {}
    for key, g in sorted(groups.items()):
        fractions = g.pop('fraction_values')
        result[key] = {**g, 'new_overlap_fraction_median': statistics.median(fractions) if fractions else None,
                       'new_overlap_fraction_min': min(fractions) if fractions else None,
                       'new_overlap_fraction_max': max(fractions) if fractions else None}
    report = {'status': 'complete', 'training_data_sha256': sha(VIEW / 'train.jsonl'),
        'annotation_sha256': sha(ANN), 'script_sha256': sha(Path(__file__)),
        'groups': result, 'examples': examples,
        'limitations': ['Retrospective character-offset coverage, not training or evidence of improved performance.',
            'Fractional character overlap is a weighting heuristic; tokenizer offsets, Unicode and role ambiguity can complicate interpretation.',
            'No fraction of a token gradient is known to be causally attributable to the overlapping characters.',
            'Candidate roles have not been independently verified by humans.',
            'Output-only token spans cannot fully represent deleted input characters.']}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('x', encoding='utf8', newline='\n') as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write('\n')
    print('FRACTIONAL_COVERAGE_AUDIT_COMPLETE', str(DEST), sha(DEST), flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
