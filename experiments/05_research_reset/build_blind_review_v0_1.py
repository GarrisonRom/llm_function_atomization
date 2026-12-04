#!/usr/bin/env python3
"""Create a development-only, stratified and condition-blinded review queue."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/experiments/scale_four_operations_v0_1'
ASSESS = ROOT / 'outputs/experiments/research_reset_v0_1/development_reassessment'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/blind_review'
QUOTAS = {'produce': {'span': 8, 'number': 4},
          'judge': {'anli_judge': 4, 'table_judge': 4, 'scifact_judge': 4},
          'choose': {'mcq': 6, 'table_choice': 4},
          'change': {'python': 4, 'redact': 4}}
CONDITIONS = ('base', 'produce_sft', 'judge_sft', 'choose_sft', 'change_sft', 'mixed_sft', 'base_skill', 'mixed_sft_skill')


def h(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()]


def sample_rank(row):
    return h('research-reset-review-v1|' + row['sample_id'])


def select(rows, n, interesting):
    # Half are deliberately selected for visible assessment-method disagreement;
    # the other half use fixed hash order, balanced over available languages.
    chosen, used = [], set()
    for row in sorted(rows, key=sample_rank):
        if row['sample_id'] in interesting and len(chosen) < (n + 1) // 2:
            chosen.append(row)
            used.add(row['sample_id'])
    pools = collections.defaultdict(list)
    for row in sorted(rows, key=sample_rank):
        if row['sample_id'] not in used:
            pools[row['language']].append(row)
    while len(chosen) < n:
        progressed = False
        for language in sorted(pools, key=lambda lang: h('language-order-v1|' + lang)):
            if pools[language] and len(chosen) < n:
                chosen.append(pools[language].pop(0))
                progressed = True
        if not progressed:
            raise ValueError('Not enough rows for stratum')
    return sorted(chosen, key=sample_rank)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if not (ASSESS / 'manifest.json').is_file():
        raise FileNotFoundError('Missing completed assessment manifest')
    assessments = read(ASSESS / 'responses.jsonl')
    judged = collections.defaultdict(dict)
    for r in assessments:
        if r['condition'] in CONDITIONS:
            judged[(r['operation'], r['sample_id'])][r['condition']] = r
    by_op = {}
    for op in QUOTAS:
        rows = read(SOURCE / 'data' / f'{op}_candidate_validation.jsonl')
        preds = {}
        for cond in CONDITIONS:
            disk = 'sft' if cond == f'{op}_sft' else ('cross_' + cond if cond in ('produce_sft', 'judge_sft', 'choose_sft', 'change_sft') else cond)
            path = SOURCE / 'evaluation' / op / disk / 'predictions.jsonl'
            preds[cond] = {r['sample_id']: r for r in read(path)}
        by_op[op] = (rows, preds)
    queue, key, selection = [], [], collections.Counter()
    for op, quota in QUOTAS.items():
        rows, preds = by_op[op]
        for kind, n in quota.items():
            subset = [r for r in rows if r['task_kind'] == kind]
            interesting = set()
            for row in subset:
                vals = judged[(op, row['sample_id'])]
                if set(vals) != set(CONDITIONS):
                    raise ValueError('missing condition for ' + row['sample_id'])
                conclusions = {v['conclusion'] for v in vals.values()}
                format_recovered = any(v['format'] == 'invalid' and v['conclusion'] == 'match_reference' for v in vals.values())
                has_parse_variation = len({v['format'] for v in vals.values()}) > 1
                if len(conclusions) > 1 or format_recovered or (op == 'judge' and has_parse_variation):
                    interesting.add(row['sample_id'])
            for row in select(subset, n, interesting):
                sample_id = row['sample_id']
                case_id = 'case-' + h('case-v1|' + sample_id)[:16]
                answer_rows, answer_map = [], {}
                ordered_conditions = sorted(CONDITIONS, key=lambda c: h('order-v1|' + sample_id + '|' + c))
                for cond in ordered_conditions:
                    answer_id = 'answer-' + h('answer-v1|' + sample_id + '|' + cond)[:16]
                    answer_rows.append({'answer_id': answer_id, 'response': preds[cond][sample_id]['final_output'],
                        'review': {'format': None, 'conclusion': None, 'evidence': None, 'reason': None,
                                   'explanation_with_basis': None, 'reviewer': None, 'review_status': 'pending'}})
                    answer_map[answer_id] = cond
                queue.append({'case_id': case_id, 'operation': op, 'task_kind': kind, 'language': row['language'],
                              'instruction': row['instruction'], 'answers': answer_rows})
                key.append({'case_id': case_id, 'sample_id': sample_id, 'answer_conditions': answer_map,
                            'source': row['source'], 'reference_target': row.get('target'), 'reference_context': row['context'],
                            'selection_marked_interesting': sample_id in interesting})
                selection[f'{op}/{kind}'] += 1
    queue.sort(key=lambda x: h('queue-order-v1|' + x['case_id']))
    if len({r['case_id'] for r in queue}) != len(queue):
        raise ValueError('case ID collision')
    DEST.mkdir(parents=True)
    for name, rows in (('blind_queue.jsonl', queue), ('private_mapping_and_reference.jsonl', key)):
        with (DEST / name).open('x', encoding='utf8', newline='\n') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = {'status': 'prepared_unreviewed', 'case_count': len(queue),
                'answer_count': sum(len(r['answers']) for r in queue), 'counts': dict(sorted(selection.items())),
                'conditions_per_case': len(CONDITIONS), 'human_reviewed': 0,
                'queue_sha256': sha(DEST / 'blind_queue.jsonl'), 'private_key_sha256': sha(DEST / 'private_mapping_and_reference.jsonl'),
                'scorer_manifest_sha256': sha(ASSESS / 'manifest.json'), 'queue_script_sha256': sha(Path(__file__)),
                'limitations': ['Targeted and hash-selected sample, not a representative error-rate estimate.',
                                'Condition names and reference labels withheld, though output style can reveal identity.',
                                'Independent human review and adjudication not yet completed.',
                                'Skill conditions include additional verification and/or retries.']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('BLIND_QUEUE_PREPARED', json.dumps({k: manifest[k] for k in ('case_count', 'answer_count', 'counts', 'human_reviewed')}), flush=True)


if __name__ == '__main__':
    main()
