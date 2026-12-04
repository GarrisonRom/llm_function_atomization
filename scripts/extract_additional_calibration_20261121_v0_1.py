#!/usr/bin/env python3
"""Extract further calibration-only cases after the earlier group partition."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import shutil

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
SRC = ROOT / 'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
IDX = ROOT / 'outputs/data_audits/real_process_calibration_partition_20261120_v0_1/calibration_empty_index.jsonl.gz'
DEST = ROOT / 'outputs/data_audits/semantic_calibration_extract_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')


def rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(value):
    return hashlib.sha256(('coedit-quarantine-calibration-20261120-v1|' + value).encode()).hexdigest()


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('calibration extract destination exists')
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError('remote reserve unavailable')
    index = list(rows(IDX))
    selected = []
    for operation in ('judge', 'choose'):
        groups, ordered_ids = set(), []
        for row in index:
            if row['candidate_operation'] != operation or row['source_group_sha256'] in groups:
                continue
            groups.add(row['source_group_sha256'])
            ordered_ids.append(row['sample_id'])
        if len(ordered_ids) != 25:
            raise ValueError('expected 25 calibration groups for ' + operation)
        selected.extend(ordered_ids[10:25])
    selected_set = set(selected)
    request_file = SRC / 'requests_unreviewed.jsonl.gz'
    overlap_file = SRC / 'overlap_leads.jsonl.gz'
    reference_file = SRC / 'source_annotations_unverified.jsonl.gz'
    leads = {r['sample_id']: r for r in rows(overlap_file)}
    by_id, coedit = {}, []
    # The compressed source must be parsed sequentially, but content from
    # protected groups is not retained or examined for selection.
    for record in rows(request_file):
        sid = record['sample_id']
        if sid in selected_set:
            by_id[sid] = record
        elif record['adapted_operation_to_review'] == 'change' and leads[sid]['status'] == 'overlap_lead_quarantine':
            coedit.append(record)
    if set(by_id) != selected_set:
        raise ValueError('missing selected calibration requests')
    types = Counter(str(r.get('source_task_type')) for r in coedit)
    selected_coedit = []
    for typ in sorted(types):
        bucket = sorted((r for r in coedit if str(r.get('source_task_type')) == typ),
                        key=lambda r: (rank(r['sample_id']), r['sample_id']))
        selected_coedit.extend(bucket[2:5])
    co_ids = {r['sample_id'] for r in selected_coedit}
    references = {r['sample_id']: r for r in rows(reference_file) if r['sample_id'] in co_ids}
    if set(references) != co_ids:
        raise ValueError('missing overlap-quarantined CoEdIT references')
    result = {
        'selection': 'Judge and Choose distinct groups 11-25 of the pre-existing calibration order; CoEdIT rows 3-5 per source type in overlap quarantine by the pre-existing fixed hash.',
        'status': 'calibration_only_not_protected_not_human_reviewed',
        'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (IDX, request_file, overlap_file, reference_file)},
        'real_process_calibration': [by_id[sid] for sid in selected],
        'coedit_overlap_calibration': [{'request': r, 'reference': references[r['sample_id']],
                                         'overlap_lead': leads[r['sample_id']]} for r in selected_coedit],
    }
    STAGE.mkdir(parents=True, exist_ok=False, mode=0o700)
    path = STAGE / 'source_subset.json'
    with path.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': result['status'],
                'source_subset_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
                'counts': {'judge': 15, 'choose': 15, 'change_coedit_overlap': len(selected_coedit)},
                'reviewers_completed': 0,
                'warning': 'Source answers and adapted tasks are not verified; historical overlap cases cannot be independent test cases.'}
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    STAGE.rename(DEST)
    print(json.dumps(manifest['counts'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
