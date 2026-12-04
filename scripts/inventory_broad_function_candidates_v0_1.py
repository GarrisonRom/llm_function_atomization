#!/usr/bin/env python3
"""Profile existing training-side candidates and prepare a source-preserving review queue.

This does not label quality, manufacture answers, produce a training dataset,
read final-test references, or declare the selected records independent.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import shutil
import time
import traceback

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DEST = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')
SEED = 'broad-process-review-source-group-20261120-v1'
GROUPS_PER_STRATUM = 20
OPS = {'produce', 'judge', 'choose', 'change'}
REASONS = {'annotator_reason', 'source_annotator_reason', 'reason', 'rationale', 'explanation', 'justification'}
EVIDENCE = {'evidence', 'evidence_text', 'evidence_sets', 'evidence_spans', 'evidence_sentences', 'supporting_facts'}


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(*items):
    payload = json.dumps(items, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return hashlib.sha256(payload.encode('utf8')).hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with tmp.open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


def present(value):
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {'unknown', 'not_annotated', 'not_provided'}
    return bool(value) if isinstance(value, (list, dict)) else value is not None


def named_field_present(obj, names):
    if isinstance(obj, dict):
        return any(k in names and present(v) for k, v in obj.items()) or any(
            named_field_present(v, names) for v in obj.values() if isinstance(v, (dict, list)))
    if isinstance(obj, list):
        return any(named_field_present(v, names) for v in obj if isinstance(v, (dict, list)))
    return False


def bucket(n):
    if n is None:
        return 'unavailable_or_no_selected_text'
    if n == 0:
        return 'empty'
    if n < 80:
        return '1_79_chars'
    if n < 256:
        return '80_255_chars'
    if n < 1024:
        return '256_1023_chars'
    if n < 4096:
        return '1024_4095_chars'
    return '4096plus_chars'


def normalize_record(pool, row):
    source = row.get('source') or {}
    if not isinstance(source, dict) or not isinstance(row.get('sample_id'), str):
        raise ValueError('missing source object or sample id in ' + pool)
    op = row.get('operation')
    if pool == 'unlinked_ultrafeedback_review':
        hints = row.get('operation_candidates') or []
        op = '+'.join(sorted(set(str(v) for v in hints))) or 'no_operation_hint'
        # These are keyword-route hints, not verified operation labels.
        task = str(source.get('source_category') or 'unknown')
        group = row.get('prompt_group')
        language = str(row.get('language') or 'unknown')
        target_type, target_length = 'multiple_unselected_completions', None
        reason_field, evidence_field = None, None
        split = str(row.get('project_group_disposition') or 'unlinked_review_only')
        expected = 'unlinked_review_only'
    elif pool == 'helpsteer_source_views':
        task = str(row.get('subtask') or 'unknown')
        group = row.get('context_group')
        language = str(row.get('source_language_field') or 'unknown')
        target = row.get('target')
        target_type = 'source_selected_text' if isinstance(target, str) and target.strip() else 'no_selected_text'
        target_length = len(target) if isinstance(target, str) else None
        reason_field, evidence_field = None, None
        split, expected = row.get('candidate_split'), 'candidate_train'
    elif pool == 'prosocial_source_annotations':
        task = str(row.get('task_type') or 'unknown')
        group = row.get('context_group')
        language = str(row.get('language') or 'unknown')
        target_type, target_length = 'multiple_source_annotations_no_selected_target', None
        reason_field = present((row.get('reference') or {}).get('individual_annotation_reasons_original'))
        evidence_field = None
        split, expected = row.get('candidate_split'), 'candidate_train'
    elif pool == 'natural_decision_candidates':
        task = str(row.get('candidate_subtask') or 'unknown')
        group = row.get('content_group') or row.get('source_group')
        language = str(row.get('language_field') or 'unknown')
        target = (row.get('reference') or {}).get('original_response')
        target_type = 'source_response' if isinstance(target, str) and target.strip() else 'no_selected_text'
        target_length = len(target) if isinstance(target, str) else None
        reason_field, evidence_field = None, None
        split, expected = row.get('candidate_split'), 'candidate_train'
    else:
        task = str(row.get('function_id') or 'unknown')
        group = row.get('group_keys')
        language = str(row.get('language') or 'unknown')
        ref = row.get('reference') or {}
        if not isinstance(ref, dict):
            raise ValueError('unexpected master reference type')
        fields = [ref.get(k) for k in ('output_text', 'edited_text', 'edited_code', 'corrected_code')]
        texts = [x for x in fields if isinstance(x, str) and x.strip()]
        target_type = 'recognized_output_text' if texts else ('structured_reference' if ref else 'no_reference')
        target_length = len(texts[0]) if texts else None
        reason_field = named_field_present(ref, REASONS)
        evidence_field = named_field_present(ref, EVIDENCE)
        split, expected = row.get('candidate_split'), 'candidate_train'
    if pool != 'unlinked_ultrafeedback_review' and op not in OPS:
        raise ValueError('unexpected operation in ' + pool + ': ' + str(op))
    if pool != 'unlinked_ultrafeedback_review' and split != expected:
        raise ValueError('non-training row encountered in ' + pool)
    missing_group = not present(group)
    if missing_group:
        group = ['fallback_sample_id', row['sample_id']]
    if isinstance(group, list):
        group = sorted(str(x) for x in group)
    # Complete recorded key set is a convenient grouping key, not a connected-
    # component, cross-source deduplication, or proof of independent materials.
    group_id = digest('recorded_group', pool, group)
    dataset = str(source.get('dataset_id') or 'unknown')
    return {'pool': pool, 'operation_or_hint': str(op), 'source_dataset': dataset,
            'task_or_source_category': task, 'declared_language': language,
            'reference_type': target_type, 'reference_char_bucket': bucket(target_length),
            'recognized_reason_field_present': reason_field,
            'recognized_evidence_field_present': evidence_field,
            'recorded_group_digest': group_id, 'group_missing_fallback': missing_group,
            'source_candidate_split': split, 'status': 'unreviewed_not_training_ready'}


def sources():
    manifest = json.loads((ROOT / 'data/processed/functional_atoms/v0.10.2/manifest.json').read_text(encoding='utf8'))
    output = []
    for component in manifest['train_and_validation_components']:
        if component['split'] == 'candidate_train':
            output.append(('master_' + component['version'], component['path'], component['sha256']))
    for pool, directory, filename, field in (
        ('helpsteer_source_views', 'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review', 'candidate_train.jsonl.gz', 'sha256'),
        ('prosocial_source_annotations', 'data/processed/gradient_process_candidates/v0.3_dialogue_judgment_review', 'candidate_train.jsonl.gz', 'sha256'),
        ('natural_decision_candidates', 'data/processed/gradient_process_candidates/v0.7_natural_decision_review', 'candidate_train.jsonl.gz', 'sha256'),
        ('unlinked_ultrafeedback_review', 'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review', 'unlinked_review_only.jsonl.gz', 'sha256'),
    ):
        meta = json.loads((ROOT / directory / 'manifest.json').read_text(encoding='utf8'))
        output.append((pool, directory + '/' + filename, meta['files'][filename][field]))
    return output


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('refusing to overwrite an existing inventory or partial run')
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError('disk reserve below 35 GiB')
    checked = []
    for pool, rel, expected in sources():
        actual = sha_file(ROOT / rel)
        if actual != expected:
            raise ValueError('source hash mismatch: ' + rel)
        checked.append({'pool': pool, 'path': rel, 'sha256': actual})
    STAGE.mkdir(parents=True)
    started = time.monotonic()
    counts = Counter()
    profiles = defaultdict(Counter)
    heaps = defaultdict(list)
    selected = defaultdict(dict)
    last_status = 0.0
    try:
        for source in checked:
            pool, rel = source['pool'], source['path']
            path = ROOT / rel
            opener = gzip.open if path.suffix == '.gz' else open
            with opener(path, 'rt', encoding='utf8') as stream:
                for line in stream:
                    row = json.loads(line)
                    meta = normalize_record(pool, row)
                    counts['rows_total'] += 1
                    counts['pool/' + pool] += 1
                    counts['operation_or_hint/' + meta['operation_or_hint']] += 1
                    counts['missing_group_fallback'] += int(meta['group_missing_fallback'])
                    fields = ('pool', 'operation_or_hint', 'source_dataset', 'task_or_source_category',
                              'declared_language', 'reference_type', 'reference_char_bucket')
                    key = tuple(meta[f] for f in fields)
                    p = profiles[key]
                    p['rows'] += 1
                    p['reason_field_present'] += int(meta['recognized_reason_field_present'] is True)
                    p['evidence_field_present'] += int(meta['recognized_evidence_field_present'] is True)
                    p['reason_field_unchecked'] += int(meta['recognized_reason_field_present'] is None)
                    p['evidence_field_unchecked'] += int(meta['recognized_evidence_field_present'] is None)
                    p['missing_group_fallback'] += int(meta['group_missing_fallback'])
                    gid = meta['recorded_group_digest']
                    rank = int(digest(SEED, 'group', key, gid), 16)
                    row_rank = digest(SEED, 'within_group', key, gid, row['sample_id'])
                    current = selected[key].get(gid)
                    if current is not None:
                        if row_rank < current['row_rank']:
                            selected[key][gid] = {'group_rank': rank, 'row_rank': row_rank, 'meta': meta, 'original_record': row}
                    elif len(selected[key]) < GROUPS_PER_STRATUM or rank < -heaps[key][0][0]:
                        if len(selected[key]) == GROUPS_PER_STRATUM:
                            _, old_gid = heapq.heappop(heaps[key])
                            del selected[key][old_gid]
                        heapq.heappush(heaps[key], (-rank, gid))
                        selected[key][gid] = {'group_rank': rank, 'row_rank': row_rank, 'meta': meta, 'original_record': row}
                    if time.monotonic() - last_status >= 15:
                        atomic(STAGE / 'status.json', {'status': 'scanning', 'current_pool': pool,
                            'rows_total': counts['rows_total'], 'elapsed_seconds': round(time.monotonic() - started, 1)})
                        print('INVENTORY_PROGRESS', pool, counts['rows_total'], flush=True)
                        last_status = time.monotonic()
            source['rows_read'] = counts['pool/' + pool]
        records = []
        for key in sorted(selected):
            records.extend(selected[key][gid] for gid in sorted(selected[key]))
        queue_path = STAGE / 'review_queue.jsonl.gz'
        with gzip.open(queue_path, 'wt', encoding='utf8', newline='\n') as out:
            for item in records:
                out.write(json.dumps({'stratum': item['meta'], 'sample_id': item['original_record']['sample_id'],
                    'original_record': item['original_record'], 'review': {
                        'status': 'not_reviewed', 'task_fit': None, 'reference_correctness': None,
                        'evidence_alignment': None, 'reasoning_and_tradeoff': None,
                        'edit_preservation_or_execution': None, 'uncertainty_and_abstention': None,
                        'reviewer': None, 'evidence_quotes': [], 'notes': None}},
                    ensure_ascii=False, separators=(',', ':')) + '\n')
        field_names = ('pool', 'operation_or_hint', 'source_dataset', 'task_or_source_category',
                       'declared_language', 'reference_type', 'reference_char_bucket')
        table = [{**dict(zip(field_names, key)), **dict(values), 'selected_group_keys': len(selected[key])}
                 for key, values in sorted(profiles.items())]
        atomic(STAGE / 'profiles.json', {'strata': table})
        queue_counts = Counter(x['meta']['pool'] + '/' + x['meta']['operation_or_hint'] for x in records)
        summary = {'status': 'inventory_complete_review_pending', 'finished_utc': datetime.now(timezone.utc).isoformat(),
            'seed': SEED, 'groups_per_stratum_cap': GROUPS_PER_STRATUM, 'input_files': checked,
            'counts': dict(sorted(counts.items())), 'strata_count': len(table),
            'review_queue_count': len(records), 'review_queue_by_pool_operation_or_hint': dict(sorted(queue_counts.items())),
            'queue_sha256': sha_file(queue_path), 'profiles_sha256': sha_file(STAGE / 'profiles.json'),
            'script_sha256': sha_file(Path(__file__)), 'elapsed_seconds': round(time.monotonic() - started, 1),
            'limits': ['Candidate records are not independent materials or quality-approved training data.',
              'Unlinked UltraFeedback rows are review-only; their operation fields are keyword hints, not labels or approved splits.',
              'Rows from different source pools can overlap. This inventory does not merge or train on them.',
              'Grouping uses the complete recorded key set within each pool; shared partial keys and paraphrases may be missed.',
              'Character lengths and inherited language fields are descriptive, not tokenizer lengths or verified languages.',
              'Named reason/evidence field checks are incomplete and do not determine semantic correctness.',
              'Equal caps across fine strata are for broad review coverage; the queue is not a proportionate sample.',
              'No final-test references or final-test records were read.']}
        atomic(STAGE / 'summary.json', summary)
        atomic(STAGE / 'status.json', summary)
        STAGE.rename(DEST)
        print('BROAD_PROCESS_INVENTORY_COMPLETE', json.dumps({'rows': counts['rows_total'],
            'strata': len(table), 'review_queue': len(records), 'counts_by_pool': queue_counts}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        atomic(STAGE / 'status.json', {'status': 'failed_or_interrupted', 'error': str(exc),
            'traceback': traceback.format_exc(), 'rows_processed': counts['rows_total'],
            'elapsed_seconds': round(time.monotonic() - started, 1)})
        raise


if __name__ == '__main__':
    main()
