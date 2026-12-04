#!/usr/bin/env python3
"""Stage human-feedback function candidates, with grouping and overlap screening.

This builds a review pool, not a reviewed training release. Source text and all
available annotator feedback are retained. No model output or rationale is made
up. Only project input fields are read for overlap screening, never test targets.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path.cwd()
RAW = ROOT / 'data/raw/helpsteer3_process'
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.2_human_feedback_review'
STAGE = DEST.with_name(DEST.name + '.partial')
SEED = 'functional-process-human-feedback-v0.2-20261119'
REVISION = 'f6d145777bcbde96137596340fab89793acd1031'
KINDS = ('preference', 'feedback', 'edit')
PROJECT_INPUTS = (
    ('train', 'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl'),
    ('train', 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'),
    ('protected', 'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl'),
    ('protected', 'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl'),
    ('protected', 'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl'),
    ('protected', 'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl'),
)
SKIP_KEYS = {'instruction', 'role', 'id', 'item_id', 'candidate_id', 'source_label', 'type'}


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def sha(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def source_rows(kind):
    path = RAW / kind / 'train.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for i, line in enumerate(f):
            yield i, json.loads(line)


def valid_context(context):
    return (isinstance(context, list) and bool(context) and
            all(isinstance(x, dict) and nonempty(x.get('role')) and nonempty(x.get('content')) for x in context))


def context_keys(context):
    full = json.dumps([(norm(m['role']), norm(m['content'])) for m in context], ensure_ascii=False, separators=(',', ':'))
    last_user = next((m['content'] for m in reversed(context) if m['role'] == 'user'), None)
    keys = ['context:' + sha(full)]
    if last_user and len(norm(last_user)) >= 40:
        keys.append('last_user:' + sha(norm(last_user)))
    return keys


def input_strings(row, kind):
    # Include current source inputs and candidate responses. Future targets and
    # held-out project targets are never needed for this exact-match check.
    for message in row['context']:
        yield message['content']
    if kind in ('preference', 'feedback'):
        yield row['response1']
        yield row['response2']
    elif kind == 'edit':
        yield row['original_response']
        for x in row['feedback']:
            if isinstance(x, str):
                yield x


def project_strings(obj, parent=''):
    if isinstance(obj, str):
        if parent not in SKIP_KEYS:
            yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP_KEYS:
                yield from project_strings(v, k)
    elif isinstance(obj, list):
        for item in obj:
            yield from project_strings(item, parent)


def is_valid(row, kind):
    if not valid_context(row.get('context')):
        return 'invalid_context'
    if kind in ('preference', 'feedback'):
        if not nonempty(row.get('response1')) or not nonempty(row.get('response2')):
            return 'missing_response'
        if norm(row['response1']) == norm(row['response2']):
            return 'identical_responses'
    if kind == 'preference':
        if type(row.get('overall_preference')) is not int or row['overall_preference'] not in range(-3, 4):
            return 'invalid_overall_preference'
        if not isinstance(row.get('individual_preference'), list) or not any(
            isinstance(a, dict) and nonempty(a.get('reasoning')) for a in row['individual_preference']
        ):
            return 'missing_individual_reasoning'
    if kind == 'feedback':
        if not any(isinstance(row.get(k), list) and any(nonempty(s) for s in row[k]) for k in ('feedback1', 'feedback2')):
            return 'missing_feedback'
    if kind == 'edit':
        if not nonempty(row.get('original_response')) or not nonempty(row.get('edited_response')):
            return 'missing_edit'
        if not isinstance(row.get('feedback'), list) or not any(nonempty(s) for s in row['feedback']):
            return 'missing_feedback'
        if norm(row['original_response']) == norm(row['edited_response']):
            return 'unchanged_edit'
    return None


def write_jsonl(out, row):
    out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def sign(score):
    return -1 if score < 0 else (1 if score > 0 else 0)


def make_candidates(kind, i, row, group, split, old_train_overlap):
    source = {
        'dataset_id': 'nvidia/HelpSteer3', 'revision': REVISION,
        'url': 'https://huggingface.co/datasets/nvidia/HelpSteer3',
        'source_file': kind + '/train.jsonl.gz', 'source_row_index': i,
        'source_split': 'train', 'license_declared_by_source': 'CC BY 4.0',
        'rights_review': 'not_independently_reviewed',
    }
    base = {
        'schema_version': 'functional_process_review_v0.2',
        'source': source, 'source_domain': row.get('domain'),
        'source_language_field': row.get('language'),
        'language_note': 'Source language denotes prompt language or programming language; feedback may be in a different language.',
        'context_group': group, 'candidate_split': split,
        'quality': {'semantic_review': 'not_reviewed', 'ready_for_training': False,
                    'annotation_origin': 'human_annotators_according_to_source_card',
                    'exact_input_overlap_with_existing_project_train': old_train_overlap,
                    'notes': ['Annotator feedback can be mistaken or disagree; it is not a gold reference.',
                              'These written judgments are source annotations, not model internal thought or gradient spans.']},
    }
    prefix = f'helpsteer3:{kind}/train:{i}'
    if kind == 'preference':
        score = row['overall_preference']
        annotations = row['individual_preference']
        signs = sorted({sign(a['score']) for a in annotations
                        if isinstance(a, dict) and type(a.get('score')) is int and a['score'] in range(-3, 4) and a['score'] != 0})
        r = dict(base)
        r.update({'sample_id': prefix + ':choose', 'operation': 'choose',
                  'input': {'context': row['context'], 'candidates': [
                      {'source_label': 'Response 1', 'text': row['response1']},
                      {'source_label': 'Response 2', 'text': row['response2']}]},
                  'reference': {'overall_preference_source_score': score,
                                'overall_preferred_source_label': ('Response 1' if score < 0 else 'Response 2' if score > 0 else None),
                                'tie_when_overall_zero': score == 0,
                                'individual_preference_original': annotations},
                  'review_flags': {'opposing_nonzero_annotator_preferences': len(signs) > 1,
                                   'individual_signs': signs,
                                   'all_nonzero_individual_votes_disagree_with_overall': bool(signs) and score != 0 and sign(score) not in signs}})
        yield r
    elif kind == 'feedback':
        for n in (1, 2):
            feedback = row.get('feedback' + str(n))
            if not isinstance(feedback, list) or not any(nonempty(x) for x in feedback):
                continue
            r = dict(base)
            r.update({'sample_id': prefix + f':judge_response{n}', 'operation': 'judge',
                      'input': {'context': row['context'], 'response': row['response' + str(n)],
                                'source_response_label': 'Response ' + str(n)},
                      'reference': {'individual_feedback_original': feedback},
                      'review_flags': {'feedbacks_may_disagree': True}})
            yield r
    else:
        r = dict(base)
        r.update({'sample_id': prefix + ':change', 'operation': 'change',
                  'input': {'context': row['context'], 'original_response': row['original_response'],
                            'individual_feedback_original': row['feedback']},
                  'reference': {'edited_response': row['edited_response'],
                                'change_summary_original': row.get('change_summary')},
                  'review_flags': {'feedbacks_may_disagree': True}})
        yield r


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('Existing destination or partial staging directory; refusing overwrite')
    source_meta = json.loads((RAW / 'SOURCE.json').read_text(encoding='utf8'))
    if source_meta['source']['revision'] != REVISION:
        raise ValueError('Wrong upstream revision')
    raw_checksums = {}
    for kind in KINDS:
        relative = kind + '/train.jsonl.gz'
        expected = source_meta['files'][relative]['sha256']
        actual = sha_file(RAW / relative)
        if expected != actual:
            raise ValueError('Source checksum mismatch: ' + relative)
        raw_checksums[relative] = actual

    STAGE.mkdir(parents=True)
    entries, parent, key_owner, match_index = [], [], {}, defaultdict(set)
    rejected = Counter()
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for kind in KINDS:
        for i, row in source_rows(kind):
            reason = is_valid(row, kind)
            if reason:
                rejected[kind + ':' + reason] += 1
                continue
            idx = len(entries)
            keys = context_keys(row['context'])
            entries.append((kind, i, keys[0]))
            parent.append(idx)
            for key in keys:
                if key in key_owner:
                    union(idx, key_owner[key])
                else:
                    key_owner[key] = idx
            for s in input_strings(row, kind):
                normalized = norm(s)
                if len(normalized) >= 40:
                    match_index[sha(normalized)].add(idx)
        print('INDEXED_SOURCE', kind, len(entries), flush=True)

    hit_ids = {'train': set(), 'protected': set()}
    project_checksums, overlap_files = {}, Counter()
    for section, relative in PROJECT_INPUTS:
        path = ROOT / relative
        h = hashlib.sha256()
        count = 0
        with path.open('rb') as f:
            for line in f:
                h.update(line)
                row = json.loads(line)
                for value in project_strings(row.get('input', {})):
                    normalized = norm(value)
                    if len(normalized) >= 40:
                        matched = match_index.get(sha(normalized))
                        if matched:
                            hit_ids[section].update(matched)
                            count += 1
        project_checksums[relative] = h.hexdigest()
        overlap_files[relative] = count
        print('SCREENED_PROJECT_INPUTS', section, relative, 'matching_input_fields', count, flush=True)

    protected_groups = {find(i) for i in hit_ids['protected']}
    existing_train_groups = {find(i) for i in hit_ids['train']}
    group_key = {}
    for idx, (_, _, key) in enumerate(entries):
        root = find(idx)
        group_key[root] = min(key, group_key.get(root, key))
    lookup = {(kind, i): idx for idx, (kind, i, _) in enumerate(entries)}
    counts, group_sets, queue = Counter(), defaultdict(set), defaultdict(list)
    quarantined = Counter()
    outs = {s:gzip.open(STAGE / (s + '.jsonl.gz'), 'wt', encoding='utf8', newline='\n')
            for s in ('candidate_train', 'candidate_validation')}
    try:
        for kind in KINDS:
            for i, row in source_rows(kind):
                idx = lookup.get((kind, i))
                if idx is None:
                    continue
                root = find(idx)
                if root in protected_groups:
                    quarantined[kind + ':project_protected_exact_input_overlap'] += 1
                    continue
                group = group_key[root]
                old_train_overlap = root in existing_train_groups
                split = ('candidate_train' if old_train_overlap or int(sha(SEED + group)[:8], 16) % 10
                         else 'candidate_validation')
                for candidate in make_candidates(kind, i, row, group, split, old_train_overlap):
                    op = candidate['operation']
                    domain = str(row.get('domain', 'unknown'))
                    language = str(row.get('language', 'unknown'))
                    write_jsonl(outs[split], candidate)
                    counts[f'{split}/{op}'] += 1
                    counts[f'{split}/{op}/domain/{domain}'] += 1
                    counts[f'{split}/{op}/language/{language}'] += 1
                    group_sets[(split, op)].add(group)
                    if old_train_overlap:
                        counts[f'{split}/{op}/exact_old_train_input_overlap'] += 1
                    if op == 'choose':
                        if candidate['reference']['tie_when_overall_zero']:
                            counts[f'{split}/choose/overall_tie'] += 1
                        if candidate['review_flags']['opposing_nonzero_annotator_preferences']:
                            counts[f'{split}/choose/opposing_nonzero_votes'] += 1
                    if split == 'candidate_train':
                        key = (op, domain)
                        rank = sha(SEED + '|review|' + candidate['sample_id'])
                        queue[key].append((rank, candidate))
                        queue[key].sort(key=lambda x: x[0])
                        del queue[key][4:]
            print('WROTE_SOURCE', kind, flush=True)
    finally:
        for out in outs.values():
            out.close()

    with (STAGE / 'review_queue.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for key in sorted(queue):
            for rank, candidate in queue[key]:
                write_jsonl(out, {'sampling_rank':rank, 'sampling_stratum':list(key), 'candidate':candidate,
                                  'review_status':'not_reviewed'})

    files = {p.name:{'bytes':p.stat().st_size, 'sha256':sha_file(p)} for p in sorted(STAGE.iterdir()) if p.is_file()}
    manifest = {
        'version':'v0.2_human_feedback_review',
        'status':'unreviewed_candidates_not_a_training_release',
        'created_utc':datetime.now(timezone.utc).isoformat(), 'seed':SEED,
        'upstream_revision':REVISION, 'source_hashes':raw_checksums,
        'project_input_file_hashes':project_checksums,
        'project_overlap_matching_fields_per_file':dict(overlap_files),
        'source_rejections':dict(rejected), 'source_rows_quarantined_by_protected_overlap':dict(quarantined),
        'record_counts':dict(sorted(counts.items())),
        'unique_context_groups_by_split_and_operation':{'/'.join(k):len(v) for k,v in sorted(group_sets.items())},
        'files':files,
        'grouping':'Union exact normalized conversation and exact normalized last user turn of at least 40 characters across source files.',
        'split':'Hash context group to a tentative 90/10 train/validation partition; exact existing project train input matches are assigned to train; protected overlaps are excluded.',
        'overlap_scope':'Exact NFKC/casefold/whitespace-normalized individual input strings >=40 characters; ignores instructions; scans project input only, not project reference answers.',
        'limitations':[
            'Candidate records are not independently verified; annotations may be vague, wrong, biased, or mutually inconsistent.',
            'Two-response comparisons alone do not cover real-world multi-option elimination and trade-offs.',
            'Group and overlap checks do not detect substrings, paraphrases, translations, external benchmark contamination, source rights conflicts, or pretraining overlap.',
            'Project train overlap screening only examines input fields, not prior outputs, so tentative validation is not an independent final test.',
            'Source preference and helpfulness feedback are often formulaic; domain labels do not precisely distinguish math from real-world tasks.',
            'No reference is declared correct solely because an annotator wrote it; retain all available annotator opinions.',
            'No data is generated by the model under investigation; later SFT targets must be selected and reviewed explicitly.',
            'Source domain/language metadata can denote programming language; feedback language may be English for multilingual prompts.',
        ],
    }
    (STAGE / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('BUILD_COMPLETE', json.dumps({'record_counts':manifest['record_counts'],
          'groups':manifest['unique_context_groups_by_split_and_operation'],
          'quarantined':manifest['source_rows_quarantined_by_protected_overlap'],
          'source_rejections':manifest['source_rejections']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
