#!/usr/bin/env python3
"""Create blinded, unlabelled double-review queues for protected candidates.

Only candidates are packaged. No item is accepted as a final test or used for
training. Run in the server project root with source and index manifests.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
LOCAL_AUDIT = ROOT / 'outputs/data_audits/natural_holdout_20261120'
ULTRA = LOCAL_AUDIT / 'independent_review_batch_v0_1'
ULTRA_INDEX = LOCAL_AUDIT / 'frozen_candidate_indices_v0_2'
AYA = ROOT / 'data/processed/natural_function_holdout/aya_v0.1_candidates'
AYA_INDEX = LOCAL_AUDIT / 'aya_partition_v0_1'
DEST = ROOT / 'data/processed/natural_function_holdout/double_review_pack_v0.1_candidates'
STAGE = DEST.with_name(DEST.name + '.partial')
RESERVE = 35 * 1024**3
SEEDS = {'reviewer_a': 'candidate-blind-review-a-20261120-v1',
         'reviewer_b': 'candidate-blind-review-b-20261120-v1'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as f:
        yield from map(json.loads, f)


def write_gz(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='\n') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def get_indices(path):
    rows = list(records(path))
    if len(rows) != len({x['sample_id'] for x in rows}):
        raise ValueError('duplicate ID in index: ' + str(path))
    return rows


def verify_source(base):
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf8'))
    for filename in ('requests.jsonl.gz', 'source_responses.jsonl.gz'):
        if sha(base / filename) != manifest['output_sha256'][filename]:
            raise ValueError('source hash mismatch: ' + str(base / filename))
    return manifest


def verify_index(base):
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf8'))
    if sha(base / 'protected_candidate_ids.jsonl') != manifest['output_sha256']['protected_candidate_ids.jsonl']:
        raise ValueError('index hash mismatch: ' + str(base))
    return manifest


def ranked(seed, sid):
    return hashlib.sha256((seed + '|' + sid).encode()).hexdigest()


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('destination or partial already exists')
    if shutil.disk_usage(ROOT).free < RESERVE + 1024**3:
        raise RuntimeError('insufficient disk reserve')
    um, am = verify_source(ULTRA), verify_source(AYA)
    ui, ai = verify_index(ULTRA_INDEX), verify_index(AYA_INDEX)
    uindex = get_indices(ULTRA_INDEX / 'protected_candidate_ids.jsonl')
    aindex = get_indices(AYA_INDEX / 'protected_candidate_ids.jsonl')
    ukeep = {x['sample_id'] for x in uindex if x['direct_sft_overlap_screen'] == 'no_match_by_this_screen'}
    akeep = {x['sample_id'] for x in aindex}
    if len(ukeep) != 1996 or len(akeep) != 997 or ukeep & akeep:
        raise ValueError('candidate index counts unexpected')
    selected = ukeep | akeep
    request_by_id, reference_by_id = {}, {}
    for source, keep, source_name in ((ULTRA, ukeep, 'ultrachat'), (AYA, akeep, 'aya')):
        for row in records(source / 'requests.jsonl.gz'):
            sid = row['sample_id']
            if sid not in keep:
                continue
            if sid in request_by_id:
                raise ValueError('duplicate request ID')
            request_by_id[sid] = (source_name, row)
        for row in records(source / 'source_responses.jsonl.gz'):
            sid = row['sample_id']
            if sid not in keep:
                continue
            if sid in reference_by_id:
                raise ValueError('duplicate reference ID')
            reference_by_id[sid] = row
    if set(request_by_id) != selected or set(reference_by_id) != selected:
        raise ValueError('requests, reference and selected IDs disagree')
    requests, references, review = [], [], []
    group_owner, lang_counts, source_counts = {}, Counter(), Counter()
    for sid in sorted(selected):
        source_name, row = request_by_id[sid]
        response = reference_by_id[sid]
        text, ref = row.get('input'), response.get('source_response')
        if not isinstance(text, str) or not text.strip() or not isinstance(ref, str) or not ref.strip():
            raise ValueError('missing prompt or reference: ' + sid)
        group = row['known_prompt_group_sha256']
        if group in group_owner:
            raise ValueError('duplicate normalized prompt across candidate pools')
        group_owner[group] = sid
        language = row.get('source_language_code') if source_name == 'aya' else 'unverified'
        lang_counts[str(language)] += 1
        source_counts[source_name] += 1
        req = {'sample_id': sid, 'input': text, 'source': row['source'],
               'source_language_code_as_declared': language, 'known_prompt_group_sha256': group,
               'candidate_status': 'unreviewed_not_accepted_test', 'functional_label': None}
        reference = {'sample_id': sid, 'source_response': ref,
                     'reference_origin': response.get('reference_origin'),
                     'semantic_review_status': 'not_reviewed'}
        requests.append(req)
        references.append(reference)
        review.append({'sample_id': sid, 'source': row['source'],
                       'source_language_code_as_declared': language,
                       'input': text, 'source_response': ref,
                       'reviewer_id': None, 'review_status': 'not_reviewed',
                       'language_competence': None, 'material_and_task_clear': None,
                       'observed_operations': [], 'primary_operation_if_clear': None,
                       'judge_object_and_criteria': None, 'choose_alternatives_criteria_tradeoffs': None,
                       'change_original_requested_and_preserved': None,
                       'reference_completion': None, 'claim_evidence_pairs': [],
                       'reference_unsupported_or_external_claims': [], 'reasons_and_tradeoffs': None,
                       'format_and_constraints': None, 'multiple_valid_answers_or_abstention': None,
                       'rubric_proposal': None, 'sensitive_content_and_rights_status': None,
                       'overall_decision': None, 'notes': None})
    STAGE.mkdir(parents=True, exist_ok=False)
    write_gz(STAGE / 'requests_only.jsonl.gz', requests)
    write_gz(STAGE / 'source_responses_unverified.jsonl.gz', references)
    for name, seed in SEEDS.items():
        order = sorted(review, key=lambda x: (ranked(seed, x['sample_id']), x['sample_id']))
        write_gz(STAGE / (name + '_independent_review_queue.jsonl.gz'), order)
    files = ['requests_only.jsonl.gz', 'source_responses_unverified.jsonl.gz'] + [x + '_independent_review_queue.jsonl.gz' for x in SEEDS]
    manifest = {
        'status': 'double_review_pack_unreviewed_not_accepted_test',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'candidate_records': len(selected), 'unique_normalized_prompt_groups': len(group_owner),
        'by_source': dict(source_counts), 'by_declared_language': dict(lang_counts),
        'reviewer_order_seeds': SEEDS, 'ultrachat_overlap_lead_excluded': len(uindex) - len(ukeep),
        'source_manifests_sha256': {'ultrachat_batch': sha(ULTRA / 'manifest.json'),
                                    'ultrachat_partition': sha(ULTRA_INDEX / 'manifest.json'),
                                    'aya_source': sha(AYA / 'manifest.json'), 'aya_partition': sha(AYA_INDEX / 'manifest.json')},
        'script_sha256': sha(Path(__file__).resolve()), 'output_sha256': {name: sha(STAGE / name) for name in files},
        'limitations': ['All records and reference answers remain unreviewed and have no confirmed operations.',
            'Two differently ordered copies do not constitute two independent reviews.',
            'Logical file separation is not permission or access control; keep references away from model input and development.',
            'Aya test prompts previously participated in split exclusion; full project/model history and pretraining are unknown.',
            'Exact and finite-anchor screening misses paraphrases, translation, near duplicates and short inputs.',
            'Language, copyrights, privacy, scoring contracts and source-generated answers require review.',
            'No item is approved solely by appearing in this package.']}
    with (STAGE / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    STAGE.rename(DEST)
    print('REVIEW_PACK_PREPARED', json.dumps({'records': len(selected), 'by_source': dict(source_counts),
          'by_declared_language': dict(lang_counts)}), flush=True)


if __name__ == '__main__':
    main()
