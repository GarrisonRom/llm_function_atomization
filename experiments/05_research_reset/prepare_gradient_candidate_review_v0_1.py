#!/usr/bin/env python3
"""Prepare a blank, source-linked human-review worksheet for candidate roles."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/experiments/research_reset_v0_1'
REVIEW = BASE/'gradient_signal_sources_v0_1/review_candidates.jsonl'
SUMMARY = BASE/'gradient_signal_sources_v0_1/summary.json'
TRAIN = BASE/'function_gradient_weighting_v0_2/data/train.jsonl'
DEST = BASE/'gradient_signal_sources_v0_1/review_worksheet_v0_1.jsonl'


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    import hashlib
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    summary = json.loads(SUMMARY.read_text(encoding='utf8'))
    if digest(REVIEW) != summary['review_candidates_sha256'] or digest(TRAIN) != summary['training_view_sha256']:
        raise ValueError('source integrity mismatch')
    reviews = read(REVIEW)
    source = {r['sample_id']: r for r in read(TRAIN)}
    if len(reviews) != 64 or len({r['sample_id'] for r in reviews}) != len(reviews):
        raise ValueError('unexpected review selection')
    tok = AutoTokenizer.from_pretrained(ROOT/'models/base/qwen3_1_7b', local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise ValueError('fast tokenizer required')
    with DEST.open('x',encoding='utf8',newline='\n') as out:
        for candidate in reviews:
            row = source[candidate['sample_id']]
            if row['target'] != candidate['target']:
                raise ValueError('candidate target differs')
            item = {'sample_id': row['sample_id'], 'kind': candidate['kind'],
                'operation': row['operation'], 'task_kind': row['task_kind'], 'language': row['language'],
                'source': row['source'], 'group_keys': row.get('group_keys',[]),
                'instruction': row['instruction'], 'context': row['context'], 'reference_target': row['target'],
                'candidate_spans': candidate.get('candidate_spans'), 'candidate_issues': candidate.get('issues'),
                'tokens': None,
                'human_review': {'status':'unreviewed','reviewer':None,'reference_valid':None,
                    'candidate_span_valid':None,'token_boundary_valid':None,'evidence_or_reason':None,'notes':None}}
            if candidate['kind'] == 'python_boundary':
                offsets = tok(row['target'], add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
                roles = candidate['token_roles']
                fractions = candidate['heuristic_character_fractions']
                if len(offsets) != len(roles) or len(offsets) != len(fractions):
                    raise ValueError('token annotation mismatch')
                item['tokens'] = [{'index': i, 'start': start, 'end': end, 'text': row['target'][start:end],
                    'candidate_role': role, 'heuristic_modified_fraction': fraction}
                    for i, ((start,end),role,fraction) in enumerate(zip(offsets,roles,fractions,strict=True))]
            out.write(json.dumps(item,ensure_ascii=False)+'\n')
    print('GRADIENT_REVIEW_WORKSHEET_CREATED', DEST, digest(DEST), 'rows',len(reviews),flush=True)


if __name__ == '__main__':
    main()
