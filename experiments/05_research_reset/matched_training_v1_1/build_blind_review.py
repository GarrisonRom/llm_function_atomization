#!/usr/bin/env python3
"""Prepare an unreviewed, method-blinded development answer review queue."""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1'
PROTOCOL = ROOT / 'docs/protocols/matched_answer_blind_review_v1_1.md'
MODES = ('base', 'prompt', 'skill', 'sft', 'sft_prompt', 'sft_skill', 'span_focus', 'span_random')
FAMILIES = ('reading_qa_exact_control', 'source_multiple_choice', 'synthetic_constraint_table',
            'synthetic_python_repair', 'chinese_counterfactual_edit')
OPS = ('produce', 'judge', 'choose', 'change')
SEED = 'matched-answer-blind-review-2026-11-18-v1'
PER_STRATUM = 3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(*parts):
    return hashlib.sha256('|'.join((SEED, *parts)).encode('utf8')).hexdigest()


def read_predictions(path):
    rows = {}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            sample = row.get('sample_id')
            if not isinstance(sample, str) or sample in rows or not isinstance(row.get('response'), str):
                raise ValueError('invalid or duplicate prediction: ' + str(path))
            rows[sample] = row['response']
    return rows


def main():
    state = BASE / 'evaluation_queue/status.json'
    if not state.exists() or json.loads(state.read_text(encoding='utf8')).get('status') != 'complete':
        raise ValueError('original development evaluation is not complete')
    source = BASE / 'data/development_both_views.jsonl.gz'
    manifest = json.loads((source.parent / 'manifest.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'complete_candidate_labels_unreviewed' or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('candidate development data provenance mismatch')
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != 2600 or len({row['sample_id'] for row in rows}) != len(rows)
            or any(row['split'] != 'candidate_validation' for row in rows)):
        raise ValueError('unexpected development sample identities')
    all_ids = {row['sample_id'] for row in rows}
    predictions, source_hashes = {}, {}
    for mode in MODES:
        folder = BASE / 'generation' / mode
        result_path, path = folder / 'result.json', folder / 'predictions.jsonl'
        result = json.loads(result_path.read_text(encoding='utf8'))
        if (result.get('status') != 'complete' or result.get('mode') != mode
                or result.get('data_sha256') != manifest['files'][source.name]['sha256'] or result.get('prediction_sha256') != sha(path)
                or result.get('view', 'original') != 'original'):
            raise ValueError('generation provenance mismatch: ' + mode)
        predictions[mode] = read_predictions(path)
        if set(predictions[mode]) != all_ids:
            raise ValueError('prediction sample IDs mismatch: ' + mode)
        source_hashes[mode] = {'result_sha256': sha(result_path), 'predictions_sha256': sha(path)}
    pools = defaultdict(list)
    for row in rows:
        if 'original_sample_id' not in row:
            pools[(row['task_family'], row['operation'])].append(row)
    selected, counts = [], []
    for family in FAMILIES:
        for op in OPS:
            pool = sorted(pools[(family, op)], key=lambda row: rank('case', family, op, row['sample_id']))
            accepted, seen_materials, seen_keys = [], set(), set()
            for row in pool:
                keys = row.get('group_keys')
                material = row.get('material_sha256')
                if (not isinstance(keys, list) or not all(isinstance(key, str) and key for key in keys)
                        or not isinstance(material, str) or not material):
                    raise ValueError('missing source grouping')
                if material in seen_materials or seen_keys.intersection(keys):
                    continue
                accepted.append(row)
                seen_materials.add(material)
                seen_keys.update(keys)
                if len(accepted) == PER_STRATUM:
                    break
            selected.extend(accepted)
            counts.append({'family': family, 'operation': op, 'available': len(pool), 'selected': len(accepted),
                           'shortfall': PER_STRATUM - len(accepted)})
    if not selected:
        raise ValueError('no reviewable development samples')
    for row in selected:
        sample = row['sample_id']
        alias_by_mode = {mode: chr(ord('A') + i) for i, mode in
                         enumerate(sorted(MODES, key=lambda mode: rank('method_order', sample, mode)))}
        for mode in ('span_focus', 'span_random'):
            if row['operation'] == 'produce' and predictions[mode][sample] != predictions['sft'][sample]:
                raise ValueError('Produce span response differs from reused SFT adapter')
        # This provenance is withheld from the blind queue and disclosed before review.
        row['_blind_reused_aliases'] = ([alias_by_mode[name] for name in ('sft', 'span_focus', 'span_random')]
                                         if row['operation'] == 'produce' else [])
    dest = BASE / 'blind_review_v1_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError('existing blind review output retained')
    partial.mkdir(parents=True)
    queue_path, key_path = partial / 'review_queue.jsonl', partial / 'method_key.jsonl'
    review_fields = ('format', 'conclusion', 'evidence', 'reasoning', 'constraints')
    with queue_path.open('x', encoding='utf8', newline='\n') as queue, key_path.open('x', encoding='utf8', newline='\n') as key:
        for row in sorted(selected, key=lambda item: rank('presentation', item['sample_id'])):
            sample = row['sample_id']
            case = 'case-' + rank('case_id', sample)[:16]
            order = sorted(MODES, key=lambda mode: rank('method_order', sample, mode))
            answers, mapping = [], []
            for index, mode in enumerate(order):
                alias = chr(ord('A') + index)
                review = {name: {'status': 'pending', 'basis': None} for name in review_fields}
                review['naturalness'] = {'status': 'pending', 'rating_1_to_5': None, 'basis': None}
                review.update({'reviewer': None, 'reviewed_date': None})
                answers.append({'answer_id': alias, 'response': predictions[mode][sample], 'review': review})
                mapping.append({'answer_id': alias, 'mode': mode})
            # No source ID, reference, automatic evaluation or method name enters the review queue.
            queue.write(json.dumps({'case_id': case, 'task_family': row['task_family'], 'operation': row['operation'],
                                    'language': row['language'], 'prompt': row['prompt'], 'answers': answers,
                                    'review_note': ('Three blinded conditions reuse the same Produce adapter; '
                                                    'their identical responses are retained for provenance.'
                                                    if row['operation'] == 'produce' else None)},
                                   ensure_ascii=False, separators=(',', ':')) + '\n')
            key.write(json.dumps({'case_id': case, 'sample_id': sample, 'pair_id': row['pair_id'],
                                  'source_dataset': row['source_dataset'], 'group_keys': row['group_keys'],
                                  'mapping': mapping, 'reused_adapter_answer_ids': row['_blind_reused_aliases']},
                                 ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'prepared_unreviewed', 'cases': len(selected), 'answers': len(selected) * len(MODES),
              'human_reviewed': 0, 'selection_seed': SEED, 'per_stratum_target': PER_STRATUM,
              'strata': counts, 'source_sha256': sha(source), 'generation_sources': source_hashes,
              'produce_reused_sft_and_span_conditions': sum(row['operation'] == 'produce' for row in selected),
              'review_queue_sha256': sha(queue_path), 'method_key_sha256': sha(key_path),
              'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(Path(__file__)),
              'limitations': ['No review has been performed.', 'Sample is stratified, not population representative.',
                  'Shared materials may occur in different operation strata.',
                  'Source references are unreviewed and are not shown in this first blind pass.',
                  'Method identity can sometimes be inferred from output behavior.',
                  'Naturalness may not apply to short structured outputs.',
                  'No final-test data were accessed.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('MATCHED_BLIND_REVIEW_PREPARED', json.dumps({'cases': len(selected), 'answers': len(selected) * len(MODES),
          'shortfall': sum(row['shortfall'] for row in counts)}), flush=True)


if __name__ == '__main__':
    main()
