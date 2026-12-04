#!/usr/bin/env python3
"""Audit declared answer offsets, and write a non-destructive TyDiQA overlay.

Only the two candidate_train snapshots in the random-selection manifest are
read. An exact offset match is a mechanical check, not semantic approval.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'outputs/data_audits/random_master_quality_review_20261121_v0_1/selection_manifest.json'
OUT = ROOT / 'outputs/data_audits/train_passage_offset_audit_20261121_v0_1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check_span(record, span):
    """Return status, metadata. Intervals are 0-based, end-exclusive."""
    if not isinstance(span, dict):
        return 'unresolved', {'reason': 'span_not_object'}
    passage = record.get('input', {}).get('passage')
    text = span.get('text')
    if not isinstance(passage, str) or not isinstance(text, str) or not text:
        return 'unresolved', {'reason': 'missing_passage_or_span_text'}
    start_char, end_char = span.get('start_char'), span.get('end_char')
    start_byte, end_byte = span.get('start_byte'), span.get('end_byte')
    if is_int(start_char) and is_int(end_char):
        if 0 <= start_char < end_char <= len(passage) and passage[start_char:end_char] == text:
            return 'verified_character_offset', {'start_char': start_char, 'end_char': end_char}
        return 'mismatch', {'reason': 'character_interval_or_text_mismatch'}
    if is_int(start_byte) and is_int(end_byte):
        source = record.get('source') or {}
        if source.get('dataset_id') != 'tydiqa_primary':
            return 'unresolved', {'reason': 'byte_origin_not_established'}
        left, right = source.get('passage_start_byte'), source.get('passage_end_byte')
        if not (is_int(left) and is_int(right)):
            return 'unresolved', {'reason': 'missing_document_passage_bounds'}
        data = passage.encode('utf-8')
        a, b = start_byte - left, end_byte - left
        if not (0 <= left <= start_byte < end_byte <= right and len(data) == right - left):
            return 'mismatch', {'reason': 'document_or_passage_byte_interval_invalid'}
        if data[a:b] != text.encode('utf-8'):
            return 'mismatch', {'reason': 'relative_byte_text_mismatch'}
        try:
            prefix, prefix_plus = data[:a].decode('utf-8'), data[:b].decode('utf-8')
        except UnicodeDecodeError:
            return 'mismatch', {'reason': 'byte_interval_breaks_utf8_character'}
        x, y = len(prefix), len(prefix_plus)
        if passage[x:y] != text:
            return 'mismatch', {'reason': 'roundtrip_character_text_mismatch'}
        return 'verified_document_byte_offset', {
            'document_start_byte': start_byte, 'document_end_byte': end_byte,
            'document_passage_start_byte': left, 'document_passage_end_byte': right,
            'passage_start_byte': a, 'passage_end_byte': b,
            'passage_start_char': x, 'passage_end_char': y,
        }
    return 'unresolved', {'reason': 'no_recognized_complete_offset_pair'}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    selection = json.loads(SAMPLE.read_text(encoding='utf-8'))
    expected = selection['source_file_sha256']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with tempfile.TemporaryDirectory(prefix='.offset_audit_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            audit = stack.enter_context((stage / 'span_audit.jsonl').open('w', encoding='utf-8', newline='\n'))
            overlay = stack.enter_context((stage / 'passage_relative_overlay.jsonl').open('w', encoding='utf-8', newline='\n'))
            quarantine = stack.enter_context((stage / 'unresolved_offset_quarantine.jsonl').open('w', encoding='utf-8', newline='\n'))
            for relative, expected_sha in sorted(expected.items()):
                source_path = ROOT / relative
                h = hashlib.sha256()
                rows = span_rows = 0
                statuses = Counter()
                dataset_statuses = defaultdict(Counter)
                item_statuses = Counter()
                with source_path.open('rb') as stream:
                    for line_number, line in enumerate(stream, 1):
                        h.update(line)
                        rows += 1
                        record = json.loads(line)
                        spans = (record.get('reference') or {}).get('acceptable_source_spans')
                        if not spans:
                            continue
                        span_rows += 1
                        dataset = (record.get('source') or {}).get('dataset_id', 'unknown')
                        results = []
                        if not isinstance(spans, list):
                            spans = [spans]
                        for index, span in enumerate(spans):
                            status, details = check_span(record, span)
                            statuses[status] += 1
                            dataset_statuses[dataset][status] += 1
                            result = {'span_index': index, 'status': status, **details}
                            results.append(result)
                            if status == 'verified_document_byte_offset':
                                out = {'source_path': relative, 'source_sha256': expected_sha,
                                       'source_line_1based': line_number, 'sample_id': record.get('sample_id'),
                                       'span_index': index, **details,
                                       'status': 'coordinate_conversion_only_not_semantic_approval'}
                                overlay.write(json.dumps(out, ensure_ascii=False) + '\n')
                        item_status = ('needs_offset_review' if any(x['status'] in ('mismatch', 'unresolved') for x in results)
                                       else 'offsets_verified_only')
                        item_statuses[item_status] += 1
                        obj = {'source_path': relative, 'source_sha256': expected_sha,
                               'source_line_1based': line_number, 'sample_id': record.get('sample_id'),
                               'dataset_id': dataset, 'item_status': item_status, 'spans': results}
                        audit.write(json.dumps(obj, ensure_ascii=False) + '\n')
                        if item_status == 'needs_offset_review':
                            quarantine.write(json.dumps(obj, ensure_ascii=False) + '\n')
                if h.hexdigest() != expected_sha:
                    raise ValueError(f'source snapshot hash mismatch: {relative}')
                summaries[relative] = {'source_sha256': expected_sha, 'all_file_rows': rows,
                                       'rows_with_nonempty_spans': span_rows,
                                       'item_statuses': dict(sorted(item_statuses.items())),
                                       'span_statuses': dict(sorted(statuses.items())),
                                       'span_statuses_by_dataset': {k: dict(sorted(v.items())) for k, v in sorted(dataset_statuses.items())}}
        outputs = {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(stage.iterdir())}
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'selection_manifest_sha256': digest(SAMPLE), 'script_sha256': digest(Path(__file__)),
                    'inputs': summaries, 'outputs': outputs,
                    'limits': ['Only the listed candidate_train files are scanned.',
                               'Absent/empty acceptable_source_spans are not checked or approved.',
                               'Byte-to-passage conversion is used only for source-defined TyDiQA document offsets.',
                               'Mismatch or unknown origin is flagged, not automatically corrected.',
                               'Exact text match does not check answer semantics, rights, privacy, or train/test isolation.',
                               'Overlay is separate; original data and existing training scripts are unchanged.']}
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    main()
