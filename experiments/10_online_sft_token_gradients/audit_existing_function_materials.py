#!/usr/bin/env python3
"""Inventory existing cross-content function training candidates.

This audits the two existing project candidate_train components only. It does
not manufacture task views, generate responses, inspect held-out references,
infer cognitive spans, train a model, or claim that a source label is correct.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path.cwd()
SOURCES = (
    ('v0.9.1', ROOT / 'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl',
     'f87e66af73f480ca57a3245aa0fe37a9a2c867aaa51026a24dcd523abc1e147e'),
    ('v0.10.1', ROOT / 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl',
     'e899e00857468195266046d6bcc433fdd16a1630bf04743b313070b07d4b19e6'),
)
DEST = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/cross_content_training_audit_v0_2'
PARTIAL = DEST.with_name(DEST.name + '.partial')
OPS = ('produce', 'judge', 'choose', 'change')
OUTPUT_FIELDS = ('output_text', 'edited_text', 'edited_code', 'corrected_code')
REASON_FIELDS = ('annotator_reason', 'source_annotator_reason', 'reason', 'rationale', 'explanation', 'justification')
EVIDENCE_FIELDS = ('evidence', 'evidence_text', 'evidence_sets', 'evidence_spans', 'evidence_sentences', 'supporting_facts')
SEED = 'cross-content-train-audit-20261119-v1'


def has_value(value):
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in ('not_annotated', 'not_provided', 'unknown')
    if isinstance(value, (list, dict)):
        return bool(value)
    return value is not None


def rank(sample_id):
    return hashlib.sha256((SEED + '|' + sample_id).encode('utf8')).hexdigest()


def update_example(store, key, row, component):
    entry = {'component': component, 'sample_id': row['sample_id'],
             'operation': row['operation'], 'function_id': row.get('function_id'),
             'language': row.get('language'), 'source': row.get('source'),
             'group_keys': row.get('group_keys'), 'input': row.get('input'),
             'reference': row.get('reference'), 'quality': row.get('quality'),
             'evaluation': row.get('evaluation')}
    value = (rank(component + '|' + row['sample_id']), entry)
    candidates = store.setdefault(key, [])
    candidates.append(value)
    candidates.sort(key=lambda item: item[0])
    del candidates[2:]


def main():
    if DEST.exists() or PARTIAL.exists():
        raise FileExistsError('Refusing to overwrite prior audit output')
    ops, sources, families, languages = Counter(), Counter(), Counter(), Counter()
    versions, quality, origins = Counter(), Counter(), Counter()
    family_rows = defaultdict(Counter)
    field_rows = defaultdict(Counter)
    text_lengths = defaultdict(list)
    examples = {}
    source_files = []
    for component, path, expected in SOURCES:
        hasher = hashlib.sha256()
        file_rows = 0
        with path.open('rb') as stream:
            for line in stream:
                hasher.update(line)
                row = json.loads(line)
                if row.get('candidate_split') != 'candidate_train':
                    raise ValueError('Unexpected data split in candidate_train file')
                op = row.get('operation')
                if op not in OPS:
                    raise ValueError('Unexpected operation: ' + str(op))
                source = (row.get('source') or {}).get('dataset_id') or 'unknown'
                family = row.get('function_id') or 'unknown'
                language = row.get('language') or 'unknown'
                reference = row.get('reference') or {}
                quality_info = row.get('quality') or {}
                if not isinstance(reference, dict):
                    raise ValueError('Unexpected reference type')
                file_rows += 1
                ops[op] += 1
                sources[(op, source)] += 1
                families[(op, family)] += 1
                languages[(op, language)] += 1
                versions[(op, component)] += 1
                quality[(op, str(quality_info.get('review_status', 'not_recorded')))] += 1
                origins[(op, str(quality_info.get('reference_origin', 'not_recorded')))] += 1
                key = (op, family, source)
                profile = family_rows[key]
                profile['rows'] += 1
                field_rows[key][','.join(sorted(reference.keys()))] += 1
                if any(has_value(reference.get(k)) for k in REASON_FIELDS):
                    profile['reference_reason_field_nonempty'] += 1
                if any(has_value(reference.get(k)) for k in EVIDENCE_FIELDS):
                    profile['reference_evidence_field_nonempty'] += 1
                items = reference.get('items')
                if isinstance(items, list) and items and all(isinstance(item, dict) for item in items):
                    profile['reference_nested_items_nonempty'] += 1
                    if any(any(has_value(item.get(k)) for k in REASON_FIELDS) for item in items):
                        profile['reference_nested_item_reason_any'] += 1
                    if any(any(has_value(item.get(k)) for k in EVIDENCE_FIELDS) for item in items):
                        profile['reference_nested_item_evidence_any'] += 1
                full = [(name, reference[name]) for name in OUTPUT_FIELDS
                        if isinstance(reference.get(name), str) and reference[name].strip()]
                if len(full) > 1:
                    profile['multiple_possible_output_text_fields'] += 1
                if full:
                    profile['recognized_text_output_field_nonempty'] += 1
                    text_lengths[key].append(len(full[0][1]))
                if has_value(reference.get('answer_id')) or has_value(reference.get('label')):
                    profile['reference_has_answer_id_or_label'] += 1
                # A language-specific view makes multilingual coverage inspectable without classification.
                sample_language = language if language not in ('en', 'und', 'unknown') else 'en_or_und'
                update_example(examples, (op, family, source, sample_language), row, component)
        actual = hasher.hexdigest()
        if actual != expected:
            raise ValueError('Source digest mismatch for ' + component)
        source_files.append({'component': component, 'path': str(path.relative_to(ROOT)),
                             'sha256': actual, 'candidate_train_rows': file_rows})
    profiles = []
    for (op, family, source), values in sorted(family_rows.items()):
        lengths = text_lengths[(op, family, source)]
        profile = {'operation': op, 'function_id': family, 'source_dataset': source,
                   **dict(values), 'reference_field_combinations': dict(field_rows[(op, family, source)]),
                   'recognized_output_text_length_characters': (
                       {'median': statistics.median(lengths), 'minimum': min(lengths), 'maximum': max(lengths)}
                       if lengths else None)}
        profiles.append(profile)
    def table(counter, names):
        return [dict(zip(names, key), count=value) for key, value in sorted(counter.items())]
    report = {'status': 'complete_read_only_inventory_not_semantic_review',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'sources': source_files,
        'candidate_rows_by_operation': dict(ops),
        'counts_by_source': table(sources, ('operation', 'source_dataset')),
        'counts_by_function': table(families, ('operation', 'function_id')),
        'counts_by_language': table(languages, ('operation', 'language')),
        'counts_by_component': table(versions, ('operation', 'component')),
        'counts_by_recorded_quality_status': table(quality, ('operation', 'review_status')),
        'counts_by_recorded_reference_origin': table(origins, ('operation', 'reference_origin')),
        'function_source_reference_profiles': profiles,
        'sample_selection': 'Up to two deterministic hash-selected examples per operation, function, source and language group; candidate_train only.',
        'limitations': [
            'Counts are candidate records, not independent source documents, accepted training examples or validated functional processes.',
            'Reference field presence does not establish correctness, completeness or human review.',
            'Reason and evidence detection only recognizes named top-level fields and fields within reference.items; it can miss information elsewhere.',
            'A reason field can be a categorical code, a template, or an unreviewed source comment rather than an adequate explanation.',
            'Recognized output text fields are a limited list; absence does not prove no target is available.',
            'Character lengths are not tokenizer lengths. Different operations have different output contracts.',
            'Source language is inherited metadata; und is unknown. No automatic language or function reclassification is performed.',
            'No prompt, answer, rationale, operation label or span is created or modified by this inventory.',
            'Data are not forced into all four operations per material; any cross-function pairing needs source support.',
            'Original source-group separation and upstream license constraints remain applicable.',
        ]}
    PARTIAL.mkdir(parents=True)
    examples_path = PARTIAL / 'source_examples.jsonl'
    with examples_path.open('x', encoding='utf8', newline='\n') as out:
        for key in sorted(examples):
            for _, entry in examples[key]:
                out.write(json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n')
    report['examples'] = {'count': sum(len(v) for v in examples.values()),
                          'file': examples_path.name,
                          'sha256': hashlib.sha256(examples_path.read_bytes()).hexdigest()}
    (PARTIAL / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    PARTIAL.rename(DEST)
    print('CROSS_CONTENT_AUDIT_COMPLETE', json.dumps({'counts': report['candidate_rows_by_operation'],
          'examples': report['examples'], 'profile_count': len(profiles)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
