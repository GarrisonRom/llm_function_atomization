#!/usr/bin/env python3
"""Select a traceable small direct-reading set from four train-side sources."""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import heapq
import json


ROOT = Path(__file__).resolve().parents[1]
GROUND = ROOT / 'data/processed/grounded_judge_review_staging_20261121_v0_2'
HELP = ROOT / 'data/raw/helpsteer3_process'
OUT = ROOT / 'outputs/data_audits/grounded_process_direct_review_20261121_v0_1'
SEED = 'grounded-process-direct-review-20261121-v1'
PER_SOURCE = 3
MAX_CHARS = 7000
SPECS = (
    ('ragtruth', GROUND / 'ragtruth_processed_train.review.jsonl.gz'),
    ('ragbench_emanual', GROUND / 'ragbench_emanual_train.review.jsonl.gz'),
    ('helpsteer_preference', HELP / 'preference/train.jsonl.gz'),
    ('helpsteer_edit', HELP / 'edit/train.jsonl.gz'),
)
FIELDS = {
    'ragtruth': ('query', 'context', 'output', 'hallucination_labels', 'hallucination_labels_processed', 'task_type'),
    'ragbench_emanual': ('question', 'documents', 'response', 'documents_sentences', 'response_sentences',
                         'sentence_support_information', 'unsupported_response_sentence_keys', 'overall_supported_explanation'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    gm = json.loads((GROUND / 'manifest.json').read_text(encoding='utf8'))
    hm = json.loads((HELP / 'SOURCE.json').read_text(encoding='utf8'))
    selected, source_info = [], []
    for name, path in SPECS:
        if path.is_relative_to(GROUND):
            spec = next(x for x in gm['sources'] if x['file'] == path.name)
            expected = spec['sha256_output']
        else:
            expected = hm['files'][path.relative_to(HELP).as_posix()]['sha256']
        if sha(path) != expected:
            raise RuntimeError('source hash mismatch: ' + str(path))
        heap, eligible = [], 0
        with gzip.open(path, 'rt', encoding='utf8') as f:
            for file_row, line in enumerate(f):
                row = json.loads(line)
                obj = row['source_record'] if path.is_relative_to(GROUND) else row
                projected = {k: obj.get(k) for k in FIELDS[name]} if name in FIELDS else obj
                if len(json.dumps(projected, ensure_ascii=False)) > MAX_CHARS:
                    continue
                eligible += 1
                key = int(hashlib.sha256((SEED + '|' + name + '|' + str(file_row)).encode('utf8')).hexdigest(), 16)
                item = {'source_group': name, 'file_row_index_zero_based': file_row,
                        'source_path': path.relative_to(ROOT).as_posix(), 'source_file_sha256': expected,
                        'original_source_path': row.get('source_path') if path.is_relative_to(GROUND) else path.relative_to(ROOT).as_posix(),
                        'original_source_row_index_zero_based': row.get('source_row_index_zero_based') if path.is_relative_to(GROUND) else file_row,
                        'record': projected}
                entry = (-key, file_row, item)
                if len(heap) < PER_SOURCE:
                    heapq.heappush(heap, entry)
                elif key < -heap[0][0]:
                    heapq.heapreplace(heap, entry)
        if len(heap) != PER_SOURCE:
            raise RuntimeError('too few size-eligible records: ' + name)
        chosen = [x[2] for x in sorted(heap, key=lambda x: -x[0])]
        selected.extend(chosen)
        source_info.append({'name': name, 'path': path.relative_to(ROOT).as_posix(),
                            'sha256': expected, 'eligible_after_size_filter': eligible, 'selected': len(chosen)})
    OUT.mkdir(parents=True)
    data = OUT / 'selected_records.jsonl'
    data.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in selected), encoding='utf8')
    manifest = {'status': 'selected_for_current_assistant_reading_not_approved',
                'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
                'selection': 'three smallest SHA-256 values per source over seed, group and source file row after character cap',
                'character_cap': MAX_CHARS, 'source_groups': source_info, 'records': len(selected),
                'selection_sha256': sha(data), 'script_sha256': sha(Path(__file__)),
                'limits': ['Source and length quotas make this nonrepresentative.',
                           'Complete selected evidence, response and relevant upstream feedback fields are retained; source records remain available by pointer.',
                           'Selection does not approve semantics, rights, privacy, training or final-test use.']}
    (OUT / 'selection_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'selected': len(selected), 'sources': source_info}, ensure_ascii=False))


if __name__ == '__main__':
    main()
