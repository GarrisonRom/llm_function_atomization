#!/usr/bin/env python3
"""Preselect development cases and later package the four paired core answers.

Selection uses only row metadata and is recorded before core outputs are ready.
The assessor's worksheet contains no method names or candidate references.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
MODES = ('base', 'sft', 'skill', 'sft_skill')
SEED = 'functional-skill-review-20261118-v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def keyed_hash(*parts):
    return hashlib.sha256('\x1f'.join((SEED, *parts)).encode('utf8')).hexdigest()


def source_rows(cfg):
    data = ROOT / cfg['data_directory']
    path = data / 'development_both_views.jsonl.gz'
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if manifest['status'] != 'complete_candidate_labels_unreviewed' or sha(path) != manifest['files'][path.name]['sha256']:
        raise ValueError('candidate development source changed')
    rows = {}
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            sample = row['sample_id']
            if sample in rows or row['split'] != 'candidate_validation':
                raise ValueError('duplicate or non-development sample')
            rows[sample] = row
    if len(rows) != 2600:
        raise ValueError('unexpected number of development records')
    return path, rows


def select(cfg, source, rows):
    run = ROOT / cfg['run_directory']
    dest = run / 'review_selection_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    generation_state = {mode: {'result_exists': (run / 'generation' / mode / 'result.json').exists(),
                               'prediction_file_exists': (run / 'generation' / mode / 'predictions.jsonl').exists()}
                        for mode in MODES}
    if generation_state['skill']['prediction_file_exists'] or generation_state['sft_skill']['prediction_file_exists']:
        raise ValueError('selection must precede Skill generation')
    strata = defaultdict(list)
    for row in rows.values():
        key = (row['operation'], row['task_family'], row['language'])
        strata[key].append(row)
    selected = []
    strata_sizes = []
    for key, members in sorted(strata.items()):
        ordered = sorted(members, key=lambda x: keyed_hash('sample', *key, x['sample_id']))
        used_materials = set()
        picks = []
        for row in ordered:
            if row['material_sha256'] not in used_materials:
                picks.append(row)
                used_materials.add(row['material_sha256'])
            if len(picks) == 2:
                break
        strata_sizes.append({'operation': key[0], 'task_family': key[1], 'language': key[2],
                             'eligible_views': len(members), 'selected': len(picks)})
        for priority, row in enumerate(picks, 1):
            selected.append({'sample_id': row['sample_id'], 'priority': priority,
                             'operation': key[0], 'task_family': key[1], 'language': key[2],
                             'material_sha256': row['material_sha256']})
    selection = {'status': 'preselected_without_using_generated_answers', 'seed': SEED,
                 'selected_at_utc': datetime.now(timezone.utc).isoformat(), 'generation_state': generation_state,
                 'rule': 'up to two distinct materials per operation/family/language; lowest fixed hashes first',
                 'references_sha256': sha(source), 'config_sha256': sha(CONFIG),
                 'script_sha256': sha(Path(__file__)), 'strata': strata_sizes, 'selected': selected,
                 'limitations': ['Candidate development cases, not final-test cases.',
                    'Stratification oversamples small language strata; unweighted review rates are not population estimates.',
                    'Separate operations may share a material and are not independent.',
                    'References and semantic correctness are not independently human reviewed.']}
    partial = dest.with_name(dest.name + '.partial')
    if partial.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)
    (partial / 'selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('REVIEW_PRESELECTED', len(selected), 'cases', len(strata), 'strata', flush=True)


def assemble(cfg, source, rows):
    run = ROOT / cfg['run_directory']
    selection_path = run / 'review_selection_v0_1/selection.json'
    plan = json.loads(selection_path.read_text(encoding='utf8'))
    if (plan['status'] != 'preselected_without_using_generated_answers' or plan['references_sha256'] != sha(source)
            or plan['config_sha256'] != sha(CONFIG) or plan['script_sha256'] != sha(Path(__file__))):
        raise ValueError('review selection provenance mismatch')
    predictions = {}
    predictions_hashes = {}
    for mode in MODES:
        folder = run / 'generation' / mode
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        path = folder / 'predictions.jsonl'
        if (result.get('status') != 'complete' or result.get('mode') != mode
                or result.get('data_sha256') != sha(source) or result.get('config_sha256') != sha(CONFIG)
                or result.get('prediction_sha256') != sha(path)):
            raise ValueError('generation provenance mismatch: ' + mode)
        values = {}
        with path.open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['sample_id'] in values or not isinstance(row['response'], str):
                    raise ValueError('duplicate or malformed prediction')
                values[row['sample_id']] = row['response']
        if set(values) != set(rows):
            raise ValueError('prediction IDs do not match references: ' + mode)
        predictions[mode] = values
        predictions_hashes[mode] = sha(path)
    dest = run / 'blinded_review_v0_1'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    with (partial / 'review_cases.jsonl').open('x', encoding='utf8', newline='\n') as cases, \
         (partial / 'private_mapping_and_candidates.jsonl').open('x', encoding='utf8', newline='\n') as mapping:
        for number, item in enumerate(plan['selected'], 1):
            sample = item['sample_id']
            row = rows[sample]
            if any(row[key] != item[key] for key in ('operation', 'task_family', 'language', 'material_sha256')):
                raise ValueError('selected case metadata changed')
            order = list(MODES)
            random.Random(int(keyed_hash('aliases', sample), 16)).shuffle(order)
            case_id = f'R{number:04d}'
            answers = []
            aliases = {}
            for letter, mode in zip('ABCD', order, strict=True):
                aliases[letter] = mode
                answers.append({'answer_id': letter, 'response': predictions[mode][sample],
                                'review': {'format': None, 'conclusion_or_decision': None,
                                           'evidence': None, 'reason': None, 'task_completion': None,
                                           'basis_and_notes': ''}})
            public = {'review_case_id': case_id, 'priority': item['priority'], 'operation': row['operation'],
                      'task_family': row['task_family'], 'language': row['language'],
                      'prompt': row['prompt'], 'answers': answers}
            private = {'review_case_id': case_id, 'sample_id': sample, 'aliases_to_condition': aliases,
                       'candidate_target': row['target'], 'candidate_verifier_json': row['verifier_json'],
                       'source_dataset': row['source_dataset'], 'material_sha256': row['material_sha256']}
            cases.write(json.dumps(public, ensure_ascii=False, separators=(',', ':')) + '\n')
            mapping.write(json.dumps(private, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'status': 'ready_for_blinded_review_not_reviewed', 'cases': len(plan['selected']),
              'answers': len(plan['selected']) * len(MODES), 'selection_sha256': sha(selection_path),
              'references_sha256': sha(source), 'predictions_sha256': predictions_hashes,
              'worksheet_sha256': sha(partial / 'review_cases.jsonl'),
              'mapping_sha256': sha(partial / 'private_mapping_and_candidates.jsonl'),
              'script_sha256': sha(Path(__file__)),
              'limitations': plan['limitations'] + ['Aliases obscure condition names but stylistic clues may remain.',
                'No human or semantic review is implied by creation of this package.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('BLINDED_REVIEW_READY', report['cases'], 'cases', report['answers'], 'answers', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'assemble'))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source, rows = source_rows(cfg)
    (select if args.action == 'select' else assemble)(cfg, source, rows)


if __name__ == '__main__':
    main()
