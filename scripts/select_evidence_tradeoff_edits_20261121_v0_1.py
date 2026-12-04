#!/usr/bin/env python3
"""Select train-side records for direct evidence, tradeoff and edit review."""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import heapq
import json
import re


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/data_audits/evidence_tradeoff_edits_direct_review_20261121_v0_1'
SEED = 'evidence-tradeoff-edits-20261121-v1'
SPECS = (
    ('judge_ragtruth', 'data/processed/grounded_judge_review_staging_20261121_v0_2/ragtruth_processed_train.review.jsonl.gz', 3),
    ('judge_ragbench', 'data/processed/grounded_judge_review_staging_20261121_v0_2/ragbench_emanual_train.review.jsonl.gz', 2),
    ('judge_scifact', 'data/processed/halueval_scifact_review_staging_20261121_v0_1/scifact_train_claims.review.jsonl.gz', 3),
    ('choose_preference', 'data/raw/helpsteer3_process/preference/train.jsonl.gz', 6),
    ('change_feedback', 'data/raw/helpsteer3_process/edit/train.jsonl.gz', 2),
    ('change_code', 'data/raw/helpsteer3_process/edit/train.jsonl.gz', 2),
    ('change_coedit', 'data/raw/coedit/train.jsonl', 3),
)
SELECT_WORDS = re.compile(r'\b(choose|select|which|compare|recommend|prefer|option|trade.?off|decision|best)\b', re.I)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def lines(path):
    opener = gzip.open if path.name.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf8') as f:
        for i, line in enumerate(f):
            yield i, json.loads(line)


def expected_digest(path):
    if '/data/processed/grounded_judge_review_staging_' in path.as_posix():
        manifest = json.loads((path.parent / 'manifest.json').read_text(encoding='utf8'))
        return next(x['sha256_output'] for x in manifest['sources'] if x['file'] == path.name)
    if '/data/processed/halueval_scifact_review_staging_' in path.as_posix():
        manifest = json.loads((path.parent / 'manifest.json').read_text(encoding='utf8'))
        return next(x['sha256'] for x in manifest['outputs'] if x['file'] == path.name)
    source_dir = ROOT / 'data/raw' / path.relative_to(ROOT / 'data/raw').parts[0]
    source = json.loads((source_dir / 'SOURCE.json').read_text(encoding='utf8'))
    relative = path.relative_to(source_dir).as_posix()
    if isinstance(source['files'], dict):
        return source['files'][relative]['sha256']
    return next(x['sha256'] for x in source['files'] if (x.get('path') or x.get('name')) == relative)


def project(group, wrapper):
    if group.startswith('judge_rag'):
        r = wrapper['source_record']
        if group == 'judge_ragtruth':
            return {k: r.get(k) for k in ('query', 'context', 'output', 'hallucination_labels', 'hallucination_labels_processed')}
        return {k: r.get(k) for k in ('question', 'documents', 'response', 'documents_sentences', 'response_sentences',
                                      'sentence_support_information', 'unsupported_response_sentence_keys', 'overall_supported_explanation')}
    if group == 'judge_scifact':
        return {k: wrapper.get(k) for k in ('source_claim', 'linked_cited_or_evidence_documents', 'structural_review_leads')}
    return wrapper


def eligible(group, row, projected):
    cap = 7800 if group.startswith('judge_') else 6500
    if len(json.dumps(projected, ensure_ascii=False)) > cap:
        return False
    if group == 'judge_scifact':
        return bool(row['source_claim'].get('evidence')) and bool(row.get('linked_cited_or_evidence_documents'))
    if group == 'choose_preference':
        context = ' '.join(x.get('content', '') for x in row.get('context', []) if x.get('role') == 'user')
        return row.get('domain') == 'general' and bool(SELECT_WORDS.search(context))
    if group == 'change_feedback':
        return row.get('domain') in ('general', 'multilingual')
    if group == 'change_code':
        return row.get('domain') == 'code'
    return True


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    previous = ROOT / 'outputs/data_audits/grounded_process_direct_review_20261121_v0_1/selected_records.jsonl'
    previous_rows = set()
    for _, row in lines(previous):
        previous_rows.add((row.get('original_source_path'), row.get('original_source_row_index_zero_based')))
    chosen, details = [], []
    for group, relative, quota in SPECS:
        path = ROOT / relative
        expected = expected_digest(path)
        if sha(path) != expected:
            raise RuntimeError('source checksum mismatch: ' + relative)
        heap, valid = [], 0
        for i, wrapper in lines(path):
            source_path = wrapper.get('source_path') or wrapper.get('source_file') or relative
            source_row = wrapper.get('source_row_index_zero_based', i)
            if (source_path, source_row) in previous_rows:
                continue
            record = project(group, wrapper)
            if not eligible(group, wrapper, record):
                continue
            valid += 1
            score = int(hashlib.sha256((SEED + '|' + group + '|' + str(i)).encode()).hexdigest(), 16)
            obj = {'group': group, 'review_file': relative, 'review_file_sha256': expected,
                   'review_file_row_index_zero_based': i, 'source_path': source_path,
                   'source_row_index_zero_based': source_row, 'record': record}
            entry = (-score, i, obj)
            if len(heap) < quota:
                heapq.heappush(heap, entry)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, entry)
        if len(heap) != quota:
            raise RuntimeError('insufficient records in ' + group + ': ' + str(valid))
        chosen.extend(x[2] for x in sorted(heap, key=lambda x: -x[0]))
        details.append({'group': group, 'eligible': valid, 'selected': quota, 'input_sha256': expected})
    OUT.mkdir(parents=True)
    selected = OUT / 'selected_records.jsonl'
    selected.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in chosen), encoding='utf8')
    result = {'status': 'selected_train_source_material_not_reviewed',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED, 'groups': details,
              'selected': len(chosen), 'selected_sha256': sha(selected), 'script_sha256': sha(Path(__file__)),
              'prior_selection_sha256': sha(previous),
              'limits': ['Fixed source quota, length cap and Choose keyword filter make this nonrepresentative.',
                         'Only one earlier source-row selection is explicitly excluded; older derived records can still overlap.',
                         'Only files labeled train are selected; underlying documents can be shared across splits.',
                         'Selection gives no semantic, license, privacy, training or test approval.']}
    (OUT / 'selection_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'selected': len(chosen), 'groups': details}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
